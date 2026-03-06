"""
aria/agent/tools/registry.py
Tool registry: stores all tools and dispatches execution.
Inspired by PicoClaw's tool registry (MIT License).
"""
from __future__ import annotations

import json
import logging
from typing import Any

from .base import Tool, ToolResult

logger = logging.getLogger("aria.agent.registry")


class ToolRegistry:
    """Holds registered tools and executes them by name."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Register a tool, overwriting any existing tool with the same name."""
        self._tools[tool.name] = tool
        logger.debug("Registered tool: %s", tool.name)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def all_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def to_openai_schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI function-calling schemas for all registered tools."""
        return [t.to_openai_schema() for t in self._tools.values()]

    def to_anthropic_schemas(self) -> list[dict[str, Any]]:
        """Return Anthropic tool schemas for all registered tools."""
        return [t.to_anthropic_schema() for t in self._tools.values()]

    def execute(self, name: str, arguments: dict[str, Any] | str) -> ToolResult:
        """Execute a tool by name.

        Args:
            name:      Tool name.
            arguments: Dict of arguments, or JSON string to be parsed.
        Returns:
            ToolResult – never raises.
        """
        tool = self._tools.get(name)
        if tool is None:
            msg = f"Unknown tool: {name!r}"
            logger.warning(msg)
            return ToolResult.error(msg)

        # Parse JSON-string arguments (e.g. from Claude or OpenAI)
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                return ToolResult.error(f"Failed to parse tool arguments JSON: {exc}")

        try:
            logger.info("Executing tool %s with args %s", name, arguments)
            result = tool.execute(arguments)
            if result.is_error:
                logger.warning("Tool %s returned error: %s", name, result.for_llm)
            else:
                logger.debug("Tool %s succeeded: %s", name, result.for_llm[:120])
            return result
        except Exception as exc:  # noqa: BLE001
            logger.exception("Tool %s raised an exception", name)
            return ToolResult.error(f"Tool execution failed: {exc}")
