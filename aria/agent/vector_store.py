"""
aria/agent/vector_store.py
ChromaDB-backed vector store for ARIA's memory system.

Three collections:
  - aria_memory   : long-term factual memories (semantic search)
  - aria_lessons  : past-mistake lessons (semantic search)
  - aria_notes    : daily notes with date metadata (filtered + semantic search)

Embeddings use ChromaDB's default (sentence-transformers/all-MiniLM-L6-v2),
which runs fully offline. Optionally override with OpenAI embeddings via env var.

Design goals:
  - Drop-in replacement for the flat-markdown approach
  - On every write, also export a human-readable .md file (aria_memory_export.md etc.)
  - Semantic retrieval: given the current user message, return only relevant items
  - Graceful fallback if chromadb is unavailable (logs a warning, returns empty)
"""
from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

logger = logging.getLogger("aria.agent.vector_store")


def _get_embedding_fn():
    """Return the embedding function to use.

    Priority:
      1. OpenAI embeddings (ARIA_EMBED_MODEL=openai + OPEN_AI_API_KEY)
      2. ChromaDB default (all-MiniLM-L6-v2, offline, no API key needed)
    """
    use_openai = os.getenv("ARIA_EMBED_MODEL", "").lower() == "openai"
    if use_openai:
        api_key = os.getenv("OPEN_AI_API_KEY", os.getenv("OPENAI_API_KEY", ""))
        if api_key:
            try:
                from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
                return OpenAIEmbeddingFunction(
                    api_key=api_key,
                    model_name=os.getenv("ARIA_EMBED_MODEL_NAME", "text-embedding-3-small"),
                )
            except Exception as exc:
                logger.warning("OpenAI embedding function unavailable: %s — falling back to default", exc)
    # Default: chromadb ships all-MiniLM-L6-v2 bundled via chromadb[default]
    return None  # ChromaDB uses its default embedding fn when None


def _make_id(text: str, prefix: str = "") -> str:
    """Deterministic ID based on content hash."""
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    return f"{prefix}{digest}" if prefix else digest


# ─────────────────────────────────────────────────────────────────────────────

class AriaVectorStore:
    """ChromaDB-backed persistent vector store for ARIA's memory system.

    Args:
        workspace: Path to ARIA's workspace directory.
        persist_dir: Override the ChromaDB persist path (default: workspace/chroma/).
    """

    _COLLECTION_MEMORY  = "aria_memory"
    _COLLECTION_LESSONS = "aria_lessons"
    _COLLECTION_NOTES   = "aria_notes"

    def __init__(self, workspace: str, persist_dir: str | None = None) -> None:
        self._workspace = Path(workspace)
        self._persist = Path(persist_dir) if persist_dir else self._workspace / "chroma"
        self._persist.mkdir(parents=True, exist_ok=True)
        self._export_dir = self._workspace / "memory"
        self._export_dir.mkdir(parents=True, exist_ok=True)

        self._client: Any = None
        self._initialized = False
        self._embed_fn: Any = None

        self._init_db()

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        try:
            import chromadb
            self._client = chromadb.PersistentClient(path=str(self._persist))
            self._embed_fn = _get_embedding_fn()
            self._col_memory  = self._get_or_create(self._COLLECTION_MEMORY)
            self._col_lessons = self._get_or_create(self._COLLECTION_LESSONS)
            self._col_notes   = self._get_or_create(self._COLLECTION_NOTES)
            self._initialized = True
            logger.info("ChromaDB initialized at %s", self._persist)
        except ImportError:
            logger.warning("chromadb not installed — vector memory disabled. Run: pip install chromadb")
        except Exception as exc:
            logger.error("ChromaDB init failed: %s", exc)

    def _get_or_create(self, name: str):
        kwargs: dict = {"name": name}
        if self._embed_fn is not None:
            kwargs["embedding_function"] = self._embed_fn
        return self._client.get_or_create_collection(**kwargs)

    # ------------------------------------------------------------------
    # ── Memory ──────────────────────────────────────────────────────────
    # ------------------------------------------------------------------

    def add_memory(self, text: str, metadata: dict | None = None) -> str:
        """Add or update a long-term memory entry. Returns the entry ID."""
        if not self._initialized:
            return ""
        doc_id = _make_id(text, "mem_")
        meta = {"ts": datetime.now().isoformat(), **(metadata or {})}
        try:
            self._col_memory.upsert(
                ids=[doc_id],
                documents=[text],
                metadatas=[meta],
            )
            self._export_collection(self._COLLECTION_MEMORY, "MEMORY.md")
            return doc_id
        except Exception as exc:
            logger.error("add_memory failed: %s", exc)
            return ""

    def query_memory(self, query: str, n: int = 5) -> list[str]:
        """Return the N most semantically relevant memory entries for a query."""
        if not self._initialized:
            return []
        try:
            count = self._col_memory.count()
            if count == 0:
                return []
            results = self._col_memory.query(
                query_texts=[query],
                n_results=min(n, count),
            )
            return results["documents"][0] if results["documents"] else []
        except Exception as exc:
            logger.error("query_memory failed: %s", exc)
            return []

    def get_all_memories(self) -> list[str]:
        """Return all memories (for fallback/export)."""
        if not self._initialized:
            return []
        try:
            result = self._col_memory.get()
            return result.get("documents", [])
        except Exception as exc:
            logger.error("get_all_memories failed: %s", exc)
            return []

    def replace_all_memories(self, text: str) -> None:
        """Replace all memories with a new block of text (treats each paragraph as an entry)."""
        if not self._initialized:
            return
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        # Clear existing
        try:
            existing = self._col_memory.get()["ids"]
            if existing:
                self._col_memory.delete(ids=existing)
        except Exception:
            pass
        for para in paragraphs:
            self.add_memory(para)

    # ------------------------------------------------------------------
    # ── Lessons ─────────────────────────────────────────────────────────
    # ------------------------------------------------------------------

    def add_lesson(self, text: str) -> str:
        """Append a new lesson. Returns entry ID."""
        if not self._initialized:
            return ""
        doc_id = _make_id(text + datetime.now().isoformat(), "les_")
        meta = {"ts": datetime.now().isoformat(), "date": datetime.now().strftime("%Y-%m-%d %H:%M")}
        try:
            self._col_lessons.upsert(
                ids=[doc_id],
                documents=[text],
                metadatas=[meta],
            )
            self._export_collection(self._COLLECTION_LESSONS, "LESSONS.md")
            return doc_id
        except Exception as exc:
            logger.error("add_lesson failed: %s", exc)
            return ""

    def query_lessons(self, query: str, n: int = 5) -> list[str]:
        """Return the N most relevant lessons for the given query."""
        if not self._initialized:
            return []
        try:
            count = self._col_lessons.count()
            if count == 0:
                return []
            results = self._col_lessons.query(
                query_texts=[query],
                n_results=min(n, count),
            )
            return results["documents"][0] if results["documents"] else []
        except Exception as exc:
            logger.error("query_lessons failed: %s", exc)
            return []

    def get_all_lessons(self) -> list[tuple[str, str]]:
        """Return all lessons as (date, text) pairs."""
        if not self._initialized:
            return []
        try:
            result = self._col_lessons.get(include=["documents", "metadatas"])
            docs = result.get("documents", [])
            metas = result.get("metadatas", [])
            return [(m.get("date", ""), d) for m, d in zip(metas, docs)]
        except Exception as exc:
            logger.error("get_all_lessons failed: %s", exc)
            return []

    # ------------------------------------------------------------------
    # ── Daily Notes ─────────────────────────────────────────────────────
    # ------------------------------------------------------------------

    def add_note(self, text: str, date_str: str | None = None) -> str:
        """Add a daily note entry."""
        if not self._initialized:
            return ""
        now = datetime.now()
        date_str = date_str or now.strftime("%Y-%m-%d")
        doc_id = _make_id(text + now.isoformat(), "note_")
        meta = {
            "ts": now.isoformat(),
            "date": date_str,
            "time": now.strftime("%H:%M"),
        }
        try:
            self._col_notes.upsert(
                ids=[doc_id],
                documents=[text],
                metadatas=[meta],
            )
            self._export_notes()
            return doc_id
        except Exception as exc:
            logger.error("add_note failed: %s", exc)
            return ""

    def get_notes_for_date(self, date_str: str) -> list[str]:
        """Return all notes for a specific date string (YYYY-MM-DD)."""
        if not self._initialized:
            return []
        try:
            results = self._col_notes.get(where={"date": {"$eq": date_str}})
            return results.get("documents", [])
        except Exception as exc:
            logger.error("get_notes_for_date failed: %s", exc)
            return []

    def get_recent_notes(self, days: int = 3) -> list[str]:
        """Return all notes from the past N days."""
        if not self._initialized:
            return []
        all_notes: list[str] = []
        for delta in range(days):
            date = (datetime.now() - timedelta(days=delta)).strftime("%Y-%m-%d")
            all_notes.extend(self.get_notes_for_date(date))
        return all_notes

    def query_notes(self, query: str, days: int = 7, n: int = 5) -> list[str]:
        """Semantically search notes from the past N days."""
        if not self._initialized:
            return []
        try:
            count = self._col_notes.count()
            if count == 0:
                return []
            # Filter by date range using where clause
            cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
            results = self._col_notes.query(
                query_texts=[query],
                n_results=min(n, count),
                where={"date": {"$gte": cutoff}},
            )
            return results["documents"][0] if results["documents"] else []
        except Exception as exc:
            # Fallback: get all recent without filter
            logger.debug("query_notes with filter failed (%s) — falling back to get_recent_notes", exc)
            return self.get_recent_notes(days)[:n]

    # ------------------------------------------------------------------
    # ── Export to Markdown (human-readable backup) ──────────────────────
    # ------------------------------------------------------------------

    def _export_collection(self, collection_name: str, filename: str) -> None:
        """Write a human-readable markdown export of a collection."""
        try:
            if collection_name == self._COLLECTION_MEMORY:
                col = self._col_memory
            elif collection_name == self._COLLECTION_LESSONS:
                col = self._col_lessons
            else:
                col = self._col_notes

            result = col.get(include=["documents", "metadatas"])
            docs = result.get("documents", [])
            metas = result.get("metadatas", [])

            lines = [f"# {filename.replace('.md', '')} (ChromaDB export)\n"]
            for doc, meta in zip(docs, metas):
                ts = meta.get("date") or meta.get("ts", "")
                lines.append(f"\n## {ts}\n\n{doc}\n")

            (self._export_dir / filename).write_text("\n".join(lines), encoding="utf-8")
        except Exception as exc:
            logger.debug("Export to %s failed: %s", filename, exc)

    def _export_notes(self) -> None:
        """Export recent notes in daily-file format."""
        try:
            result = self._col_notes.get(include=["documents", "metadatas"])
            docs = result.get("documents", [])
            metas = result.get("metadatas", [])

            # Group by date
            by_date: dict[str, list[tuple[str, str]]] = {}
            for doc, meta in zip(docs, metas):
                d = meta.get("date", "unknown")
                t = meta.get("time", "")
                by_date.setdefault(d, []).append((t, doc))

            for date_str, entries in by_date.items():
                month = date_str[:7].replace("-", "")
                month_dir = self._export_dir / month
                month_dir.mkdir(exist_ok=True)
                day_file = month_dir / f"{date_str.replace('-', '')}.md"
                lines = [f"# {date_str}\n"]
                for t, text in sorted(entries):
                    lines.append(f"- {t}: {text}")
                day_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except Exception as exc:
            logger.debug("Notes export failed: %s", exc)

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    @property
    def is_available(self) -> bool:
        return self._initialized

    def stats(self) -> dict[str, int]:
        if not self._initialized:
            return {}
        try:
            return {
                "memories": self._col_memory.count(),
                "lessons": self._col_lessons.count(),
                "notes": self._col_notes.count(),
            }
        except Exception:
            return {}
