"""
aria/agent/session.py
Session manager: conversation history, summarization, and context compression.
Inspired by PicoClaw's session/summary architecture.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("aria.agent.session")

Message = dict[str, Any]  # {"role": str, "content": str, ...}

# Summarization thresholds (mirrors PicoClaw defaults)
SUMMARIZE_MSG_THRESHOLD = 20      # messages in history
SUMMARIZE_TOKEN_RATIO = 0.75     # trigger at 75 % of context window
CHARS_PER_TOKEN_ESTIMATE = 4     # rough heuristic


class SessionManager:
    """Manages per-session conversation history and optional summaries.

    Histories are persisted to JSON files inside workspace/sessions/.
    """

    def __init__(self, workspace: str) -> None:
        self._sessions_dir = Path(workspace) / "sessions"
        self._sessions_dir.mkdir(parents=True, exist_ok=True)
        self._history: dict[str, list[Message]] = {}
        self._summaries: dict[str, str] = {}

    # ------------------------------------------------------------------
    # History access
    # ------------------------------------------------------------------

    def get_history(self, session_key: str) -> list[Message]:
        if session_key not in self._history:
            self._history[session_key] = self._load(session_key)
        return list(self._history.get(session_key, []))

    def add_message(self, session_key: str, role: str, content: str) -> None:
        if session_key not in self._history:
            self._history[session_key] = self._load(session_key)
        self._history[session_key].append({"role": role, "content": content})

    def add_full_message(self, session_key: str, message: Message) -> None:
        """Add a pre-built message dict (e.g. tool-call or tool-result message)."""
        if session_key not in self._history:
            self._history[session_key] = self._load(session_key)
        self._history[session_key].append(message)

    def clear(self, session_key: str) -> None:
        self._history[session_key] = []
        self._summaries.pop(session_key, None)
        path = self._path(session_key)
        if path.exists():
            path.unlink()

    # ------------------------------------------------------------------
    # Summary support
    # ------------------------------------------------------------------

    def get_summary(self, session_key: str) -> str:
        return self._summaries.get(session_key, "")

    def set_summary(self, session_key: str, summary: str) -> None:
        self._summaries[session_key] = summary

    # ------------------------------------------------------------------
    # Compression (force-drop oldest 50 % of messages on context overflow)
    # ------------------------------------------------------------------

    def compress(self, session_key: str) -> None:
        history = self._history.get(session_key, [])
        if len(history) <= 4:
            return
        mid = len(history) // 2
        kept = history[mid:]
        self._history[session_key] = kept
        logger.info(
            "Compressed session %s: dropped %d messages, kept %d",
            session_key,
            mid,
            len(kept),
        )

    def should_summarize(self, session_key: str, context_window: int = 128_000) -> bool:
        history = self._history.get(session_key, [])
        if len(history) > SUMMARIZE_MSG_THRESHOLD:
            return True
        token_estimate = sum(len(m.get("content", "")) for m in history) // CHARS_PER_TOKEN_ESTIMATE
        threshold = int(context_window * SUMMARIZE_TOKEN_RATIO)
        return token_estimate > threshold

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, session_key: str) -> None:
        try:
            history = self._history.get(session_key, [])
            data = {
                "session_key": session_key,
                "history": history,
                "summary": self._summaries.get(session_key, ""),
            }
            self._path(session_key).write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to save session %s: %s", session_key, exc)

    def _load(self, session_key: str) -> list[Message]:
        try:
            path = self._path(session_key)
            if not path.exists():
                return []
            data = json.loads(path.read_text(encoding="utf-8"))
            # Also restore summary
            if data.get("summary"):
                self._summaries[session_key] = data["summary"]
            return data.get("history", [])
        except Exception as exc:
            logger.warning("Failed to load session %s: %s", session_key, exc)
            return []

    def _path(self, session_key: str) -> Path:
        safe = session_key.replace("/", "_").replace(":", "_").replace(" ", "_")
        return self._sessions_dir / f"{safe}.json"
