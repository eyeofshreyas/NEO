"""
aria/agent/cache.py
Lightweight in-memory response cache with TTL eviction.
Avoids redundant (expensive) LLM calls for identical inputs within a session.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from threading import RLock
from typing import Any

logger = logging.getLogger("aria.agent.cache")


class ResponseCache:
    """Thread-safe in-memory LLM response cache with TTL expiry.

    Usage::

        cache = ResponseCache(ttl=120)          # 2-minute TTL
        key = cache.make_key(messages, tools)
        result = cache.get(key)
        if result is None:
            result = llm_call(...)
            cache.set(key, result)
    """

    def __init__(self, ttl: int = 120, max_entries: int = 200) -> None:
        self._ttl = ttl
        self._max = max_entries
        self._store: dict[str, tuple[Any, float]] = {}  # key → (value, expires_at)
        self._lock = RLock()
        self._hits = 0
        self._misses = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def make_key(self, messages: list[dict], tools: list[dict]) -> str:
        """Build a deterministic cache key from messages + tools."""
        payload = json.dumps(
            {"messages": messages, "tools": tools},
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, key: str) -> Any | None:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None
            value, expires_at = entry
            if time.monotonic() > expires_at:
                del self._store[key]
                self._misses += 1
                return None
            self._hits += 1
            logger.debug("Cache HIT (hits=%d, misses=%d)", self._hits, self._misses)
            return value

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            if len(self._store) >= self._max:
                self._evict_oldest()
            self._store[key] = (value, time.monotonic() + self._ttl)

    def invalidate(self, key: str | None = None) -> None:
        """Remove a specific entry or clear all."""
        with self._lock:
            if key is None:
                self._store.clear()
            else:
                self._store.pop(key, None)

    @property
    def stats(self) -> dict[str, int]:
        return {"hits": self._hits, "misses": self._misses, "size": len(self._store)}

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _evict_oldest(self) -> None:
        """Remove the entry with the earliest expiry (or any if tied)."""
        if not self._store:
            return
        oldest_key = min(self._store, key=lambda k: self._store[k][1])
        del self._store[oldest_key]
