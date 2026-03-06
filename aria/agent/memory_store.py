"""
aria/agent/memory_store.py
ChromaDB-backed memory store with a markdown fallback.

Primary store: AriaVectorStore (ChromaDB, semantic search)
Fallback:      Flat markdown files (when chromadb unavailable)

The public API is unchanged so existing callers need no modification.
New capability: get_memory_context(query) now semantically retrieves
the most relevant memories for the current user message.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger("aria.agent.memory")


class MarkdownMemoryStore:
    """Persistent memory store backed by ChromaDB (with markdown export fallback).

    Keeps the same public interface as the original markdown-only store,
    but now writes to and reads from ChromaDB for semantic retrieval.
    A human-readable markdown export is maintained automatically.
    """

    def __init__(self, workspace: str) -> None:
        self._workspace = Path(workspace)
        self._memory_dir = self._workspace / "memory"
        self._memory_file = self._memory_dir / "MEMORY.md"
        self._memory_dir.mkdir(parents=True, exist_ok=True)

        # Try to initialise the vector store; fall back gracefully
        try:
            from .vector_store import AriaVectorStore
            self._vs: "AriaVectorStore | None" = AriaVectorStore(workspace)
            if not self._vs.is_available:
                self._vs = None
        except Exception as exc:
            logger.warning("AriaVectorStore unavailable: %s — using markdown fallback", exc)
            self._vs = None

    # ------------------------------------------------------------------
    # Long-term memory
    # ------------------------------------------------------------------

    def read_long_term(self) -> str:
        """Read long-term memory. Returns all memories joined as text."""
        if self._vs:
            items = self._vs.get_all_memories()
            return "\n\n".join(items) if items else ""
        # Markdown fallback
        try:
            return self._memory_file.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""
        except Exception as exc:
            logger.warning("Failed to read MEMORY.md: %s", exc)
            return ""

    def write_long_term(self, content: str) -> None:
        """Overwrite long-term memory with a new block of text."""
        if self._vs:
            self._vs.replace_all_memories(content)
        else:
            self._memory_file.write_text(content, encoding="utf-8")
            logger.debug("MEMORY.md updated (%d chars)", len(content))

    def add_memory(self, text: str, metadata: dict | None = None) -> None:
        """Add a single fact or note to long-term memory."""
        if self._vs:
            self._vs.add_memory(text, metadata)
        else:
            # Append to MEMORY.md
            with self._memory_file.open("a", encoding="utf-8") as f:
                f.write(f"\n{text}\n")

    def query_memory(self, query: str, n: int = 5) -> list[str]:
        """Semantically retrieve up to N memories relevant to the query."""
        if self._vs:
            return self._vs.query_memory(query, n)
        # Markdown fallback: return all (no semantic search available)
        content = self.read_long_term()
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
        return paragraphs[:n]

    # ------------------------------------------------------------------
    # Daily notes
    # ------------------------------------------------------------------

    def _today_path(self) -> Path:
        now = datetime.now()
        month_dir = self._memory_dir / now.strftime("%Y%m")
        month_dir.mkdir(parents=True, exist_ok=True)
        return month_dir / now.strftime("%Y%m%d.md")

    def read_today(self) -> str:
        if self._vs:
            notes = self._vs.get_notes_for_date(datetime.now().strftime("%Y-%m-%d"))
            return "\n".join(notes)
        try:
            return self._today_path().read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""

    def append_today(self, content: str) -> None:
        """Append a timestamped entry to today's daily note."""
        if self._vs:
            self._vs.add_note(content)
            return
        # Markdown fallback
        today_path = self._today_path()
        timestamp = datetime.now().strftime("%H:%M")
        if not today_path.exists():
            header = f"# {datetime.now().strftime('%Y-%m-%d')}\n\n"
            today_path.write_text(header + f"- {timestamp}: {content}\n", encoding="utf-8")
        else:
            with today_path.open("a", encoding="utf-8") as f:
                f.write(f"- {timestamp}: {content}\n")

    def get_recent_notes(self, days: int = 3) -> str:
        if self._vs:
            notes = self._vs.get_recent_notes(days)
            return "\n".join(notes)
        # Markdown fallback
        parts: list[str] = []
        for delta in range(days):
            date = datetime.now() - timedelta(days=delta)
            month_dir = self._memory_dir / date.strftime("%Y%m")
            day_file = month_dir / date.strftime("%Y%m%d.md")
            if day_file.exists():
                try:
                    parts.append(day_file.read_text(encoding="utf-8"))
                except Exception:
                    pass
        return "\n\n---\n\n".join(parts)

    # ------------------------------------------------------------------
    # Context builder — now accepts an optional query for semantic retrieval
    # ------------------------------------------------------------------

    def get_memory_context(self, query: str = "") -> str:
        """Return a formatted memory block for the system prompt.

        When `query` is provided and ChromaDB is available, only the most
        semantically relevant memories and notes are returned.
        Without a query, a broad recent selection is returned.
        """
        if self._vs and query:
            # Semantic retrieval — only what's relevant to this turn
            mem_items = self._vs.query_memory(query, n=6)
            note_items = self._vs.query_notes(query, days=7, n=4)
        else:
            mem_items = self.query_memory(query or "general context", n=8)
            note_items_raw = self.get_recent_notes(3)
            note_items = [note_items_raw] if note_items_raw else []

        parts: list[str] = []
        if mem_items:
            parts.append("## Memory\n\n" + "\n\n".join(mem_items))
        if note_items:
            parts.append("## Recent Notes\n\n" + "\n\n".join(note_items))
        return "\n\n---\n\n".join(parts)

    @property
    def vector_store(self):
        """Expose the underlying AriaVectorStore for advanced use."""
        return self._vs
