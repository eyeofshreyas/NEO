"""
aria/agent/context.py
ContextBuilder: assembles the full message list for LLM calls.
Reads workspace markdown context files (IDENTITY.md, SOUL.md, USER.md, etc.)
and injects memory + conversation history.
Ported from PicoClaw's pkg/agent/context.go (MIT License).
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger("aria.agent.context")

Message = dict[str, Any]


class ContextBuilder:
    """Builds the full messages array for LLM calls.

    Sources (in order, all optional):
      1. IDENTITY.md  – who ARIA is
      2. SOUL.md      – personality / values
      3. USER.md      – user context (Shreyas's preferences, etc.)
      4. Current date/time
      5. Memory context (MEMORY.md + recent daily notes)
      6. Session summary (if history was compressed)
      7. Conversation history
      8. Latest user message
    """

    def __init__(self, workspace: str) -> None:
        self._workspace = Path(workspace)
        self._base_prompt: str | None = None

    # ------------------------------------------------------------------
    # Workspace file reading
    # ------------------------------------------------------------------

    def _read_ws_file(self, filename: str) -> str:
        path = self._workspace / filename
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""
        except Exception as exc:
            logger.warning("Failed to read %s: %s", filename, exc)
            return ""

    def _build_system_content(
        self,
        memory_context: str = "",
        extra_instructions: str = "",
    ) -> str:
        parts: list[str] = []

        identity = self._read_ws_file("IDENTITY.md")
        soul = self._read_ws_file("SOUL.md")
        user_ctx = self._read_ws_file("USER.md")

        if identity:
            parts.append(identity.strip())
        if soul:
            parts.append(soul.strip())
        if user_ctx:
            parts.append(user_ctx.strip())
        if extra_instructions:
            parts.append(extra_instructions.strip())

        # Date/time always included
        now = datetime.now()
        parts.append(
            f"Current date and time: {now.strftime('%A, %Y-%m-%d %H:%M')} "
            f"(IST, UTC+5:30)"
        )

        if memory_context:
            parts.append("---\n\n# Memory\n\n" + memory_context.strip())

        return "\n\n".join(parts)

    # ------------------------------------------------------------------
    # Message building
    # ------------------------------------------------------------------

    def build(
        self,
        user_message: str,
        history: list[Message] | None = None,
        summary: str = "",
        memory_context: str = "",
        extra_instructions: str = "",
    ) -> list[Message]:
        """Build the complete messages array.

        Args:
            user_message:       The latest user input.
            history:            Past conversation messages (role/content dicts).
            summary:            Compressed summary (used instead of full history
                                when history has been summarized).
            memory_context:     Formatted memory context string from MarkdownMemoryStore.
            extra_instructions: Additional system instructions to append.
        Returns:
            List of message dicts ready to pass to the LLM.
        """
        messages: list[Message] = []

        # System prompt
        system_content = self._build_system_content(memory_context, extra_instructions)
        messages.append({"role": "system", "content": system_content})

        # If a summary exists it goes first (as a compressed history marker)
        if summary:
            messages.append({
                "role": "assistant",
                "content": (
                    f"[Previous conversation summary]\n{summary}\n"
                    "[End of summary – continuing conversation]"
                ),
            })

        # Conversation history
        if history:
            messages.extend(history)

        # Current user message
        messages.append({"role": "user", "content": user_message})
        return messages
