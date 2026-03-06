"""
aria/agent/factory.py
Factory: builds a fully-configured AgentLoop with all tools wired up.
Call `build_agent_loop()` from anywhere in ARIA to get a ready-to-use loop.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .loop import AgentLoop

logger = logging.getLogger("aria.agent.factory")

# Default workspace inside the aria package directory
_DEFAULT_WORKSPACE = str(Path(__file__).parent.parent / "workspace")


def _resolve_workspace(workspace: str | None) -> str:
    ws = workspace or os.getenv("ARIA_WORKSPACE", _DEFAULT_WORKSPACE)
    path = Path(ws)
    path.mkdir(parents=True, exist_ok=True)
    # Ensure memory/ and sessions/ subdirs exist
    (path / "memory").mkdir(exist_ok=True)
    (path / "sessions").mkdir(exist_ok=True)
    (path / "skills").mkdir(exist_ok=True)
    return str(path)


def build_tool_registry(workspace: str) -> "ToolRegistry":
    """Build a ToolRegistry with all standard tools registered."""
    from .tools import (
        ToolRegistry,
        web_search_tool_from_env,
        WebFetchTool,
        ExecTool,
        filesystem_tools,
        ReadMemoryTool,
        WriteMemoryTool,
        AppendDailyNoteTool,
        ReadDailyNotesTool,
    )
    from .tools.vision import AnalyzeImageTool
    from .tools.calculator import CalculatorTool
    from .memory_store import MarkdownMemoryStore

    registry = ToolRegistry()
    memory_store = MarkdownMemoryStore(workspace)

    # Web search (multi-provider, config from env)
    registry.register(web_search_tool_from_env())
    registry.register(WebFetchTool())

    # Filesystem tools (sandboxed to workspace by default)
    restrict = os.getenv("ARIA_RESTRICT_FS", "true").lower() != "false"
    for tool in filesystem_tools(workspace, restrict=restrict):
        registry.register(tool)

    # Shell exec
    registry.register(ExecTool(
        workspace=workspace,
        restrict_to_workspace=restrict,
        timeout=int(os.getenv("ARIA_EXEC_TIMEOUT", "60")),
    ))

    # Memory tools
    registry.register(ReadMemoryTool(memory_store))
    registry.register(WriteMemoryTool(memory_store))
    registry.register(AppendDailyNoteTool(memory_store))
    registry.register(ReadDailyNotesTool(memory_store))

    # Vision tool (requires OpenAI key, gracefully disabled if missing)
    registry.register(AnalyzeImageTool())

    # Safe calculator (no API key needed)
    registry.register(CalculatorTool())

    registered = [t.name for t in registry.all_tools()]
    logger.info("Tool registry built: %s", registered)
    return registry


def build_agent_loop(
    workspace: str | None = None,
    brain: Any = None,
    model_name: str = "",
    max_iterations: int = 20,
    enable_heartbeat: bool = True,
    parallel_tools: bool = True,
    cache_ttl: int = 0,
    retry_max: int = 3,
    skills: list[str] | None = None,
    on_tool_start=None,
    on_tool_end=None,
) -> "AgentLoop":
    """Build a fully configured AgentLoop.

    Args:
        workspace:         Path to ARIA workspace dir. Defaults to aria/workspace/.
        brain:             AriaBrain instance (used for LLM calls if provided).
        model_name:        Model to use with brain (e.g. 'gpt-4o').
        max_iterations:    Max LLM → tool iterations. Default 20.
        enable_heartbeat:  Whether to start the HeartbeatScheduler.
        parallel_tools:    Execute multiple tool calls concurrently. Default True.
        cache_ttl:         Response cache TTL in seconds. 0 = disabled.
        retry_max:         Max LLM retries on rate-limit errors. Default 3.
        skills:            List of skill names from workspace/skills/ to inject.
        on_tool_start:     Optional callback(tool_name, args) on each tool call.
        on_tool_end:       Optional callback(tool_name, ToolResult) after each tool.
    Returns:
        A ready-to-use AgentLoop.
    """
    from .loop import AgentLoop
    from .heartbeat import HeartbeatScheduler

    ws = _resolve_workspace(workspace)
    registry = build_tool_registry(ws)

    model = model_name or os.getenv("ARIA_AGENT_MODEL", "gpt-4o")

    loop_kwargs: dict = dict(
        workspace=ws,
        registry=registry,
        max_iterations=max_iterations,
        parallel_tools=parallel_tools,
        cache_ttl=cache_ttl,
        retry_max=retry_max,
        skills=skills,
        on_tool_start=on_tool_start,
        on_tool_end=on_tool_end,
    )

    if brain is not None:
        loop = AgentLoop.from_brain(brain=brain, model_name=model, **loop_kwargs)
    else:
        # Direct OpenAI fallback
        api_key = os.getenv("OPEN_AI_API_KEY", os.getenv("OPENAI_API_KEY", ""))
        if not api_key:
            raise RuntimeError(
                "No LLM available: provide a `brain` AriaBrain instance or set OPEN_AI_API_KEY"
            )
        loop = AgentLoop.from_openai(api_key=api_key, model=model, **loop_kwargs)

    if enable_heartbeat:
        scheduler = HeartbeatScheduler(ws, loop)
        scheduler.load()
        scheduler.start()

    logger.info("AgentLoop ready (workspace=%s, model=%s)", ws, model)
    return loop
