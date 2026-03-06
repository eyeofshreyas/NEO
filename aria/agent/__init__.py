"""
aria/agent/__init__.py
Public API for the ARIA agent sub-package.
"""
from .loop import AgentLoop
from .memory_store import MarkdownMemoryStore
from .session import SessionManager
from .context import ContextBuilder
from .heartbeat import HeartbeatScheduler
from .reflection import ReflectionEngine, LessonsStore, TurnRecord, ToolError
from .skills import SkillsManager
from .cache import ResponseCache
from .vector_store import AriaVectorStore
from .tools import ToolRegistry, ToolResult, Tool
from . import tools
from .models import (
    AgentConfig,
    AgentRequest,
    AgentResponse,
    ToolCallRecord,
    ToolResultModel,
    MemoryEntry,
    LessonEntry,
    HealthResponse,
    AgentStats,
)

__all__ = [
    # Core
    "AgentLoop",
    "MarkdownMemoryStore",
    "SessionManager",
    "ContextBuilder",
    "HeartbeatScheduler",
    "ToolRegistry",
    "ToolResult",
    "Tool",
    "tools",
    # New
    "ReflectionEngine",
    "LessonsStore",
    "TurnRecord",
    "ToolError",
    "SkillsManager",
    "ResponseCache",
    "AriaVectorStore",
    # Pydantic models
    "AgentConfig",
    "AgentRequest",
    "AgentResponse",
    "ToolCallRecord",
    "ToolResultModel",
    "MemoryEntry",
    "LessonEntry",
    "HealthResponse",
    "AgentStats",
]
