"""
aria/agent/models.py
Pydantic models for ARIA's agent system.

Used throughout the agent, tools, API layer, and configuration.
Ensures validated, typed data at every boundary.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────

class ToolStatus(str, Enum):
    OK    = "ok"
    ERROR = "error"


class LLMProvider(str, Enum):
    OPENAI    = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE    = "google"
    OLLAMA    = "ollama"


# ─────────────────────────────────────────────────────────────────────────────
# Tool models
# ─────────────────────────────────────────────────────────────────────────────

class ToolCallRecord(BaseModel):
    """A record of a single tool invocation."""
    tool_name:   str            = Field(..., description="Name of the tool called")
    args:        dict[str, Any] = Field(default_factory=dict)
    result:      str            = Field("", description="The tool's output (for_llm)")
    is_error:    bool           = False
    duration_ms: Optional[int] = None
    timestamp:   datetime       = Field(default_factory=datetime.now)

    class Config:
        json_encoders = {datetime: lambda v: v.isoformat()}


class ToolResultModel(BaseModel):
    """Validated tool result — mirrors ToolResult dataclass but with Pydantic validation."""
    for_llm:  str  = Field("", description="Text returned to the LLM")
    for_user: str  = Field("", description="Human-readable output")
    is_error: bool = False
    silent:   bool = False

    @field_validator("for_llm", "for_user", mode="before")
    @classmethod
    def coerce_to_str(cls, v: Any) -> str:
        return str(v) if v is not None else ""

    @classmethod
    def ok(cls, text: str, user_text: str | None = None, silent: bool = False) -> "ToolResultModel":
        return cls(for_llm=text, for_user=user_text if user_text is not None else text, silent=silent)

    @classmethod
    def error(cls, message: str) -> "ToolResultModel":
        return cls(
            for_llm=f"Error: {message}",
            for_user=f"Warning Error: {message}",
            is_error=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Agent request / response
# ─────────────────────────────────────────────────────────────────────────────

class AgentRequest(BaseModel):
    """Validated request to the agent."""
    message:            str  = Field(..., min_length=1, description="User message")
    session_key:        str  = Field("default", description="Conversation session ID")
    extra_instructions: str  = Field("", description="Extra system prompt text for this turn")
    no_history:         bool = Field(False, description="Ignore saved session history")
    stream:             bool = Field(False, description="Whether to stream the response")

    @field_validator("message")
    @classmethod
    def strip_message(cls, v: str) -> str:
        return v.strip()

    @field_validator("session_key")
    @classmethod
    def validate_session_key(cls, v: str) -> str:
        # Allow alphanumeric, hyphens, underscores only
        import re
        v = v.strip()
        if not re.match(r"^[\w\-]+$", v):
            raise ValueError("session_key must be alphanumeric with hyphens/underscores only")
        return v


class AgentResponse(BaseModel):
    """Validated response from the agent."""
    content:     str                  = Field(..., description="Final assistant response")
    session_key: str                  = Field(..., description="Session this response belongs to")
    tool_calls:  list[ToolCallRecord] = Field(default_factory=list)
    iterations:  int                  = Field(0, ge=0)
    duration_ms: Optional[int]        = None
    timestamp:   datetime             = Field(default_factory=datetime.now)

    class Config:
        json_encoders = {datetime: lambda v: v.isoformat()}


class StreamChunk(BaseModel):
    """A single streamed chunk from the agent (SSE payload)."""
    type:    str = Field(..., description="'text' | 'tool_start' | 'tool_end' | 'done' | 'error'")
    content: str = Field("", description="Chunk text or tool name")
    data:    dict[str, Any] = Field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# Memory models
# ─────────────────────────────────────────────────────────────────────────────

class MemoryEntry(BaseModel):
    """A single memory fact to store."""
    text:     str              = Field(..., min_length=1, description="The memory text")
    metadata: dict[str, Any]   = Field(default_factory=dict)

    @field_validator("text")
    @classmethod
    def strip_text(cls, v: str) -> str:
        return v.strip()


class MemoryQueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    n:     int = Field(5, ge=1, le=50, description="Max results to return")


class MemoryQueryResponse(BaseModel):
    results: list[str]
    query:   str
    count:   int


class DailyNoteEntry(BaseModel):
    text:     str            = Field(..., min_length=1)
    date_str: Optional[str]  = Field(None, description="YYYY-MM-DD, defaults to today")


# ─────────────────────────────────────────────────────────────────────────────
# Lessons models
# ─────────────────────────────────────────────────────────────────────────────

class LessonEntry(BaseModel):
    """A single lesson record."""
    date:    str = ""
    content: str = Field(..., min_length=1)


class LessonsResponse(BaseModel):
    lessons: list[LessonEntry]
    count:   int


class LessonsQueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    n:     int = Field(5, ge=1, le=20)


# ─────────────────────────────────────────────────────────────────────────────
# Skills models
# ─────────────────────────────────────────────────────────────────────────────

class SkillEntry(BaseModel):
    name:    str = Field(..., description="Skill file name (without .md)")
    content: str = Field(..., description="Full markdown content of the skill")


class SkillsListResponse(BaseModel):
    skills: list[str]
    count:  int


# ─────────────────────────────────────────────────────────────────────────────
# Stats / health
# ─────────────────────────────────────────────────────────────────────────────

class VectorStoreStats(BaseModel):
    memories: int = 0
    lessons:  int = 0
    notes:    int = 0


class CacheStats(BaseModel):
    hits:   int = 0
    misses: int = 0
    size:   int = 0


class AgentStats(BaseModel):
    vector_store:   VectorStoreStats         = Field(default_factory=VectorStoreStats)
    cache:          CacheStats               = Field(default_factory=CacheStats)
    tool_failures:  dict[str, int]           = Field(default_factory=dict)
    registered_tools: list[str]              = Field(default_factory=list)


class HealthResponse(BaseModel):
    status:          str                = "ok"
    version:         str                = "1.0.0"
    vector_store_ok: bool               = True
    workspace:       str                = ""
    timestamp:       datetime           = Field(default_factory=datetime.now)

    class Config:
        json_encoders = {datetime: lambda v: v.isoformat()}


# ─────────────────────────────────────────────────────────────────────────────
# AgentConfig — Pydantic settings for the agent
# ─────────────────────────────────────────────────────────────────────────────

class AgentConfig(BaseModel):
    """Configuration for building an AgentLoop. All values validated by Pydantic."""
    model_name:        str            = Field("gpt-4o", description="LLM model identifier")
    max_iterations:    int            = Field(20, ge=1, le=100)
    parallel_tools:    bool           = True
    max_workers:       int            = Field(6, ge=1, le=32)
    cache_ttl:         int            = Field(0, ge=0, description="LLM cache TTL seconds. 0=disabled")
    retry_max:         int            = Field(3, ge=1, le=10)
    restrict_fs:       bool           = True
    exec_timeout:      int            = Field(60, ge=1, le=600)
    enable_heartbeat:  bool           = True
    workspace:         Optional[str]  = None
    skills:            list[str]      = Field(default_factory=list)
    embed_model:       str            = Field("default", description="'default' or 'openai'")

    @field_validator("model_name")
    @classmethod
    def non_empty_model(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("model_name cannot be empty")
        return v

    @classmethod
    def from_env(cls) -> "AgentConfig":
        """Load config from environment variables."""
        import os
        return cls(
            model_name=os.getenv("ARIA_AGENT_MODEL", "gpt-4o"),
            max_iterations=int(os.getenv("ARIA_MAX_ITERATIONS", "20")),
            parallel_tools=os.getenv("ARIA_PARALLEL_TOOLS", "true").lower() != "false",
            cache_ttl=int(os.getenv("ARIA_CACHE_TTL", "0")),
            retry_max=int(os.getenv("ARIA_RETRY_MAX", "3")),
            restrict_fs=os.getenv("ARIA_RESTRICT_FS", "true").lower() != "false",
            exec_timeout=int(os.getenv("ARIA_EXEC_TIMEOUT", "60")),
            enable_heartbeat=os.getenv("ARIA_HEARTBEAT", "true").lower() != "false",
            workspace=os.getenv("ARIA_WORKSPACE") or None,
        )
