"""
aria/agent/tools/base.py
Base classes for ARIA's pluggable tool system.
Inspired by PicoClaw's tool architecture (MIT License).
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ToolResult:
    """Result returned by a tool execution.

    Attributes:
        for_llm:  Text sent back to the LLM as the tool result.
        for_user: Human-readable output (can differ from for_llm).
        is_error: True when the tool failed.
        silent:   If True, the for_user output is suppressed in chat UI.
    """
    for_llm: str = ""
    for_user: str = ""
    is_error: bool = False
    silent: bool = False

    @classmethod
    def ok(cls, text: str, user_text: str | None = None, silent: bool = False) -> "ToolResult":
        """Success result."""
        return cls(for_llm=text, for_user=user_text if user_text is not None else text, silent=silent)

    @classmethod
    def silent_ok(cls, text: str) -> "ToolResult":
        """Success result that is not echoed to the user."""
        return cls(for_llm=text, for_user=text, silent=True)

    @classmethod
    def error(cls, message: str) -> "ToolResult":
        """Error result."""
        return cls(for_llm=f"Error: {message}", for_user=f"⚠️ Error: {message}", is_error=True)


class Tool(abc.ABC):
    """Abstract base class for all ARIA agent tools."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Unique tool identifier (snake_case)."""
        ...

    @property
    @abc.abstractmethod
    def description(self) -> str:
        """One-sentence description shown to the LLM."""
        ...

    @property
    @abc.abstractmethod
    def parameters(self) -> dict[str, Any]:
        """JSON Schema describing the tool's input parameters."""
        ...

    @abc.abstractmethod
    def execute(self, args: dict[str, Any]) -> ToolResult:
        """Execute the tool and return a ToolResult."""
        ...

    def to_openai_schema(self) -> dict[str, Any]:
        """Return the OpenAI function-calling schema for this tool."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_anthropic_schema(self) -> dict[str, Any]:
        """Return the Anthropic tool schema for this tool."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }
