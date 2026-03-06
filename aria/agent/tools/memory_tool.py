"""
aria/agent/tools/memory_tool.py
Tools that allow the LLM to read and write its own persistent markdown memory.
Ported from PicoClaw's memory architecture (MIT License).
"""
from __future__ import annotations

from typing import Any

from .base import Tool, ToolResult


class ReadMemoryTool(Tool):
    """Read the agent's long-term memory (MEMORY.md)."""

    def __init__(self, memory_store: "MarkdownMemoryStore") -> None:  # type: ignore[name-defined]
        self._store = memory_store

    @property
    def name(self) -> str:
        return "read_memory"

    @property
    def description(self) -> str:
        return (
            "Read the agent's long-term memory file (MEMORY.md). "
            "Contains persistent facts saved across sessions."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}, "required": []}

    def execute(self, args: dict[str, Any]) -> ToolResult:
        content = self._store.read_long_term()
        if not content:
            return ToolResult.ok("(memory is empty)")
        return ToolResult.ok(content)


class WriteMemoryTool(Tool):
    """Overwrite the agent's long-term memory (MEMORY.md)."""

    def __init__(self, memory_store: "MarkdownMemoryStore") -> None:  # type: ignore[name-defined]
        self._store = memory_store

    @property
    def name(self) -> str:
        return "write_memory"

    @property
    def description(self) -> str:
        return (
            "Overwrite the agent's long-term memory (MEMORY.md). "
            "Use this to save important facts, user preferences, or key context to remember across sessions. "
            "ALWAYS read the existing memory first, then write the complete updated version."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "The complete new memory content (markdown format)",
                }
            },
            "required": ["content"],
        }

    def execute(self, args: dict[str, Any]) -> ToolResult:
        content = str(args.get("content", ""))
        try:
            self._store.write_long_term(content)
            return ToolResult.silent_ok(f"Memory updated ({len(content)} chars)")
        except Exception as exc:  # noqa: BLE001
            return ToolResult.error(f"Failed to write memory: {exc}")


class AppendDailyNoteTool(Tool):
    """Append a timestamped entry to today's daily note."""

    def __init__(self, memory_store: "MarkdownMemoryStore") -> None:  # type: ignore[name-defined]
        self._store = memory_store

    @property
    def name(self) -> str:
        return "append_daily_note"

    @property
    def description(self) -> str:
        return (
            "Append a timestamped note to today's daily log. "
            "Great for jotting down quick notes, task progress, or observations."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "The note to append to today's daily log",
                }
            },
            "required": ["content"],
        }

    def execute(self, args: dict[str, Any]) -> ToolResult:
        content = str(args.get("content", ""))
        if not content:
            return ToolResult.error("content is required")
        try:
            self._store.append_today(content)
            return ToolResult.silent_ok("Daily note appended")
        except Exception as exc:  # noqa: BLE001
            return ToolResult.error(f"Failed to append daily note: {exc}")


class ReadDailyNotesTool(Tool):
    """Read recent daily notes (last N days)."""

    def __init__(self, memory_store: "MarkdownMemoryStore") -> None:  # type: ignore[name-defined]
        self._store = memory_store

    @property
    def name(self) -> str:
        return "read_daily_notes"

    @property
    def description(self) -> str:
        return "Read the recent daily note files from the last N days."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "days": {
                    "type": "integer",
                    "description": "Number of past days to include (1-30)",
                    "minimum": 1,
                    "maximum": 30,
                }
            },
            "required": [],
        }

    def execute(self, args: dict[str, Any]) -> ToolResult:
        days = int(args.get("days", 3))
        days = max(1, min(days, 30))
        notes = self._store.get_recent_notes(days)
        if not notes:
            return ToolResult.ok("(no daily notes found)")
        return ToolResult.ok(notes)
