"""
aria/agent/reflection.py
ReflectionEngine: ARIA's self-improvement system.

After errors or failures, the LLM is asked to reflect on what went wrong
and distill a "lesson" into the ChromaDB lessons collection (+ LESSONS.md export).
Lessons are retrieved semantically per-turn so only relevant past mistakes
are injected into the system prompt.

Design
------
  ToolError record → accumulated per session-turn
  On failure condition (tool error, max-iterations, explicit error in answer)
    → ReflectionEngine.reflect(conversation, errors) async background thread
    → LLM produces a concise lesson
    → LessonsStore.append(lesson) → ChromaDB + LESSONS.md export
  get_lessons_context(query) → semantic search → inject most relevant lessons

Failure conditions that trigger reflection:
  - One or more tool calls returned is_error=True
  - Max iterations was reached
  - Final answer starts with "I encountered an error"
"""
from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger("aria.agent.reflection")


# ─────────────────────────────────────────────────────────────────────────────
# Data models
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ToolError:
    """Record of a single tool-call failure."""
    tool_name: str
    args: dict[str, Any]
    error_message: str
    timestamp: datetime = field(default_factory=datetime.now)

    def __str__(self) -> str:
        return (
            f"Tool '{self.tool_name}' failed with args {self.args!r}.\n"
            f"Error: {self.error_message}"
        )


@dataclass
class TurnRecord:
    """Everything ARIA did in a single conversation turn."""
    user_message: str
    final_answer: str
    tool_errors: list[ToolError] = field(default_factory=list)
    hit_max_iterations: bool = False

    @property
    def has_failures(self) -> bool:
        return (
            bool(self.tool_errors)
            or self.hit_max_iterations
            or self.final_answer.lower().startswith("i encountered an error")
            or self.final_answer.lower().startswith("i've reached my thinking limit")
        )


# ─────────────────────────────────────────────────────────────────────────────
# Lessons store
# ─────────────────────────────────────────────────────────────────────────────

class LessonsStore:
    """ChromaDB-backed lesson store with markdown file export.

    Stores each learned lesson as a vector document so future turns can
    retrieve only the lessons *most relevant to the current user message*
    rather than dumping all lessons into the prompt.

    Falls back to a plain LESSONS.md file when ChromaDB is unavailable.
    """

    def __init__(self, workspace: str) -> None:
        self._path = Path(workspace) / "memory" / "LESSONS.md"
        self._path.parent.mkdir(parents=True, exist_ok=True)

        # Try ChromaDB first
        self._vs = None
        try:
            from .vector_store import AriaVectorStore
            vs = AriaVectorStore(workspace)
            if vs.is_available:
                self._vs = vs
                logger.info("LessonsStore using ChromaDB")
        except Exception as exc:
            logger.warning("LessonsStore falling back to markdown: %s", exc)

        # Ensure markdown file exists (human-readable export / fallback)
        if not self._path.exists():
            self._path.write_text(
                "# Lessons Learned\n\n"
                "ARIA's self-improvement log.\n"
                "Auto-updated after every failed interaction.\n\n",
                encoding="utf-8",
            )

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def append(self, lesson: str) -> None:
        """Append a new lesson. Saved to ChromaDB (primary) + LESSONS.md export."""
        if self._vs:
            self._vs.add_lesson(lesson)
            # ChromaDB export happens inside add_lesson
        else:
            # Pure markdown fallback
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
            entry = f"\n## {timestamp}\n\n{lesson.strip()}\n"
            with self._path.open("a", encoding="utf-8") as f:
                f.write(entry)
        logger.info("Lesson saved (%d chars)", len(lesson))

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def query(self, query_text: str, n: int = 5) -> list[str]:
        """Return the N lessons most semantically relevant to query_text."""
        if self._vs:
            return self._vs.query_lessons(query_text, n)
        # Markdown fallback — return recent lessons, no semantic ranking
        return self._get_recent_from_md(n)

    def get_recent(self, max_lessons: int = 10) -> str:
        """Return the most recent N lessons as a formatted string."""
        if self._vs:
            entries = self._vs.get_all_lessons()[-max_lessons:]
            if not entries:
                return ""
            return "\n\n".join(f"## {date}\n\n{text}" for date, text in entries)
        # Markdown fallback
        return "\n\n".join(self._get_recent_from_md(max_lessons))

    def read(self) -> str:
        """Return raw markdown export (for tests / human inspection)."""
        try:
            return self._path.read_text(encoding="utf-8")
        except Exception:
            return ""

    def _get_recent_from_md(self, n: int) -> list[str]:
        content = self.read()
        sections = content.split("\n## ")[1:]  # skip header
        recent = sections[-n:]
        return [s.strip() for s in recent if s.strip()]


# ─────────────────────────────────────────────────────────────────────────────
# Reflection engine
# ─────────────────────────────────────────────────────────────────────────────

_REFLECTION_SYSTEM_PROMPT = """\
You are ARIA's self-improvement engine.
Your job is to analyse a failed or problematic interaction and extract a concise,
actionable lesson that will prevent the same mistake in the future.

Output a short lesson (2–5 sentences) that starts directly with the insight.
Do NOT use phrases like "The lesson is" or "I learned that". Just state it plainly.
Focus on: what went wrong, why it went wrong, and the exact corrective behaviour.
"""

_REFLECTION_USER_TEMPLATE = """\
User asked: {user_message}

My final answer was: {final_answer}

{error_section}

What went wrong, and what should I do differently next time?
"""


class ReflectionEngine:
    """Runs post-turn reflection asynchronously and writes lessons to LESSONS.md.

    Usage::
        engine = ReflectionEngine(workspace, llm_callable)
        engine.record_error(tool_name, args, error_msg)   # during tool exec
        engine.maybe_reflect(turn_record)                  # after each turn
    """

    def __init__(
        self,
        workspace: str,
        llm_callable: Callable[[list[dict], list[dict]], dict],
        min_errors_to_reflect: int = 1,
    ) -> None:
        self._store = LessonsStore(workspace)
        self._llm = llm_callable
        self.min_errors_to_reflect = min_errors_to_reflect
        self._reflecting = threading.Lock()

        # Pattern tracker: tool_name → failure count across turns
        self._failure_counts: dict[str, int] = defaultdict(int)

    # ------------------------------------------------------------------
    # Called from the agent loop
    # ------------------------------------------------------------------

    def record_tool_error(self, tool_name: str, args: dict, error_msg: str) -> ToolError:
        self._failure_counts[tool_name] += 1
        return ToolError(tool_name=tool_name, args=args, error_message=error_msg)

    def maybe_reflect(self, turn: TurnRecord) -> None:
        """Trigger async reflection if the turn had failures."""
        if not turn.has_failures:
            return
        num_errors = len(turn.tool_errors)
        if num_errors < self.min_errors_to_reflect and not turn.hit_max_iterations:
            return
        # Don't stack multiple concurrent reflections
        if not self._reflecting.acquire(blocking=False):
            return
        t = threading.Thread(
            target=self._run_reflection,
            args=(turn,),
            daemon=True,
            name="aria-reflection",
        )
        t.start()

    # ------------------------------------------------------------------
    # Synchronous reflection (for testing / explicit call)
    # ------------------------------------------------------------------

    def reflect_sync(self, turn: TurnRecord) -> str:
        """Block until reflection completes, save lesson, and return it."""
        lesson = self._generate_lesson(turn)
        if lesson:
            self._store.append(lesson)
        return lesson

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _run_reflection(self, turn: TurnRecord) -> None:
        try:
            lesson = self._generate_lesson(turn)
            if lesson:
                self._store.append(lesson)
        except Exception as exc:
            logger.error("Reflection failed: %s", exc)
        finally:
            try:
                self._reflecting.release()
            except RuntimeError:
                pass

    def _generate_lesson(self, turn: TurnRecord) -> str:
        error_parts: list[str] = []
        if turn.tool_errors:
            error_parts.append("Tool errors encountered:")
            for e in turn.tool_errors:
                error_parts.append(f"  - {e}")
        if turn.hit_max_iterations:
            error_parts.append("I ran out of iterations before completing the task.")
        error_section = "\n".join(error_parts) if error_parts else "No explicit tool errors, but the answer was unsatisfactory."

        user_prompt = _REFLECTION_USER_TEMPLATE.format(
            user_message=turn.user_message,
            final_answer=turn.final_answer[:500],
            error_section=error_section,
        )
        messages = [
            {"role": "system", "content": _REFLECTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        try:
            response = self._llm(messages, [])
            lesson = response.get("content", "").strip()
            logger.debug("Generated lesson: %s", lesson[:120])
            return lesson
        except Exception as exc:
            logger.error("LLM reflection call failed: %s", exc)
            return ""

    # ------------------------------------------------------------------
    # Context injection (semantic)
    # ------------------------------------------------------------------

    def get_lessons_context(self, query: str = "", max_lessons: int = 5) -> str:
        """Return lessons relevant to `query` for system-prompt injection.

        When ChromaDB is available, retrieves only the N most semantically
        relevant lessons. Falls back to most-recent if no query provided.
        """
        if query:
            items = self._store.query(query, n=max_lessons)
        else:
            recent = self._store.get_recent(max_lessons)
            items = [recent] if recent else []
        if not items:
            return ""
        joined = "\n\n".join(items)
        return f"## Lessons From Past Mistakes\n\n{joined}"

    @property
    def lessons_store(self) -> LessonsStore:
        return self._store

    @property
    def failure_counts(self) -> dict[str, int]:
        return dict(self._failure_counts)
