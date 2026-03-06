"""
aria/api/app.py
ARIA FastAPI REST API — exposes the AgentLoop and memory system
as a production-grade HTTP service with full Pydantic validation.

Endpoints
---------
  GET  /v1/health              — liveness check
  GET  /v1/stats               — tool/cache/memory statistics
  POST /v1/agent/ask           — synchronous agent turn
  GET  /v1/agent/stream        — Server-Sent Events streaming
  GET  /v1/memory              — query long-term memory (semantic)
  POST /v1/memory              — add a memory fact
  DELETE /v1/memory            — clear all memories
  GET  /v1/memory/notes        — get recent daily notes
  POST /v1/memory/notes        — append a daily note
  GET  /v1/lessons             — get recent / query lessons
  GET  /v1/skills              — list available skills
  GET  /v1/skills/{name}       — read a skill
  PUT  /v1/skills/{name}       — create or update a skill

Run with:
  uvicorn aria.api.app:create_app --factory --reload
  or:
  python -m aria.api.app
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from aria.agent.models import (
    AgentConfig,
    AgentRequest,
    AgentResponse,
    AgentStats,
    CacheStats,
    DailyNoteEntry,
    HealthResponse,
    LessonEntry,
    LessonsQueryRequest,
    LessonsResponse,
    MemoryEntry,
    MemoryQueryRequest,
    MemoryQueryResponse,
    SkillEntry,
    SkillsListResponse,
    ToolCallRecord,
    VectorStoreStats,
)

logger = logging.getLogger("aria.api")

# ─────────────────────────────────────────────────────────────────────────────
# Global agent state (initialised at startup)
# ─────────────────────────────────────────────────────────────────────────────

_agent_loop = None
_config: AgentConfig | None = None


def _get_loop():
    if _agent_loop is None:
        raise HTTPException(status_code=503, detail="AgentLoop not initialized")
    return _agent_loop


# ─────────────────────────────────────────────────────────────────────────────
# App factory
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Initialize the AgentLoop on startup."""
    global _agent_loop, _config
    # Load .env so API keys are available regardless of how uvicorn was launched
    try:
        from dotenv import load_dotenv
        from pathlib import Path as _Path
        _env_file = _Path(__file__).resolve().parents[2] / ".env"
        if _env_file.exists():
            load_dotenv(_env_file, override=True)
            logger.info("Loaded .env from %s", _env_file)
    except ImportError:
        pass  # python-dotenv optional
    logger.info("ARIA API starting up...")
    try:
        _config = AgentConfig.from_env()
        from aria.agent.factory import build_agent_loop
        _agent_loop = build_agent_loop(
            workspace=_config.workspace,
            model_name=_config.model_name,
            max_iterations=_config.max_iterations,
            enable_heartbeat=_config.enable_heartbeat,
            parallel_tools=_config.parallel_tools,
            cache_ttl=_config.cache_ttl,
            retry_max=_config.retry_max,
            skills=_config.skills or None,
        )
        logger.info("AgentLoop ready — model=%s", _config.model_name)
    except Exception as exc:
        logger.error("AgentLoop initialization failed: %s", exc)
        _agent_loop = None
    yield
    logger.info("ARIA API shutting down.")


def create_app(config: AgentConfig | None = None) -> FastAPI:
    """Application factory. Call directly or via uvicorn --factory."""
    global _config
    if config:
        _config = config

    app = FastAPI(
        title="ARIA Agent API",
        description=(
            "REST API for ARIA's autonomous agent loop — "
            "tool-calling, semantic memory, self-improving lessons, and skills."
        ),
        version="1.0.0",
        lifespan=_lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register all route groups
    app.include_router(_health_router())
    app.include_router(_agent_router())
    app.include_router(_memory_router())
    app.include_router(_lessons_router())
    app.include_router(_skills_router())

    return app


# ─────────────────────────────────────────────────────────────────────────────
# Health & Stats routes
# ─────────────────────────────────────────────────────────────────────────────

def _health_router():
    from fastapi import APIRouter
    router = APIRouter(prefix="/v1", tags=["health"])

    @router.get("/health", response_model=HealthResponse)
    async def health():
        loop = _agent_loop
        vs_ok = (
            loop is not None
            and loop._memory.vector_store is not None
            and loop._memory.vector_store.is_available
        )
        return HealthResponse(
            status="ok" if loop else "degraded",
            vector_store_ok=vs_ok,
            workspace=str(loop._workspace) if loop else "",
        )

    @router.get("/stats", response_model=AgentStats)
    async def stats(loop=Depends(_get_loop)):
        vs = loop._memory.vector_store
        vs_stats = VectorStoreStats(**(vs.stats() if vs else {}))
        cache = loop._cache
        cache_stats = CacheStats(**(cache.stats if cache else {}))
        return AgentStats(
            vector_store=vs_stats,
            cache=cache_stats,
            tool_failures=loop._reflection.failure_counts,
            registered_tools=[t.name for t in loop.registry.all_tools()],
        )

    return router


# ─────────────────────────────────────────────────────────────────────────────
# Agent routes
# ─────────────────────────────────────────────────────────────────────────────

def _agent_router():
    from fastapi import APIRouter
    router = APIRouter(prefix="/v1/agent", tags=["agent"])

    @router.post("/ask", response_model=AgentResponse)
    async def ask(request: AgentRequest, loop=Depends(_get_loop)):
        """Run a synchronous agent turn and return the final response."""
        tool_calls_captured: list[ToolCallRecord] = []
        start = time.monotonic()

        original_tool_start = loop.on_tool_start
        original_tool_end = loop.on_tool_end

        def _capture_start(name: str, args: dict):
            tool_calls_captured.append(ToolCallRecord(tool_name=name, args=args))
            if original_tool_start:
                original_tool_start(name, args)

        def _capture_end(name: str, result):
            # Update the last matching entry
            for rec in reversed(tool_calls_captured):
                if rec.tool_name == name and not rec.result:
                    object.__setattr__(rec, "result", result.for_llm)
                    object.__setattr__(rec, "is_error", result.is_error)
                    break
            if original_tool_end:
                original_tool_end(name, result)

        loop.on_tool_start = _capture_start
        loop.on_tool_end = _capture_end

        try:
            content = await asyncio.to_thread(
                loop.run,
                request.message,
                session_key=request.session_key,
                extra_instructions=request.extra_instructions,
                no_history=request.no_history,
            )
        except Exception as exc:
            logger.exception("Agent run failed")
            raise HTTPException(status_code=500, detail=str(exc))
        finally:
            loop.on_tool_start = original_tool_start
            loop.on_tool_end = original_tool_end

        duration_ms = int((time.monotonic() - start) * 1000)
        return AgentResponse(
            content=content,
            session_key=request.session_key,
            tool_calls=tool_calls_captured,
            duration_ms=duration_ms,
        )

    @router.get("/stream")
    async def stream(
        message:     str = Query(..., description="User message"),
        session_key: str = Query("default"),
        loop=Depends(_get_loop),
    ):
        """Stream agent output as Server-Sent Events (SSE)."""

        async def _event_stream() -> AsyncGenerator[str, None]:
            queue: asyncio.Queue = asyncio.Queue()

            def _on_start(name: str, args: dict):
                queue.put_nowait({"type": "tool_start", "content": name, "data": args})

            def _on_end(name: str, result):
                queue.put_nowait({
                    "type": "tool_end",
                    "content": name,
                    "data": {"is_error": result.is_error, "result": result.for_llm[:200]},
                })

            original_start = loop.on_tool_start
            original_end = loop.on_tool_end
            loop.on_tool_start = _on_start
            loop.on_tool_end = _on_end

            async def _run():
                try:
                    result = await asyncio.to_thread(
                        loop.run, message, session_key=session_key
                    )
                    queue.put_nowait({"type": "done", "content": result, "data": {}})
                except Exception as exc:
                    queue.put_nowait({"type": "error", "content": str(exc), "data": {}})
                finally:
                    loop.on_tool_start = original_start
                    loop.on_tool_end = original_end

            task = asyncio.create_task(_run())

            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=60.0)
                    payload = json.dumps(event)
                    yield f"data: {payload}\n\n"
                    if event["type"] in ("done", "error"):
                        break
                except asyncio.TimeoutError:
                    yield "data: {\"type\": \"error\", \"content\": \"timeout\", \"data\": {}}\n\n"
                    break

            await task

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return router


# ─────────────────────────────────────────────────────────────────────────────
# Memory routes
# ─────────────────────────────────────────────────────────────────────────────

def _memory_router():
    from fastapi import APIRouter
    router = APIRouter(prefix="/v1/memory", tags=["memory"])

    @router.get("", response_model=MemoryQueryResponse)
    async def query_memory(
        q: str = Query("", description="Semantic search query (leave empty for all)"),
        n: int = Query(10, ge=1, le=50),
        loop=Depends(_get_loop),
    ):
        if q:
            results = loop._memory.query_memory(q, n=n)
        else:
            results = loop._memory.query_memory("general context", n=n)
        return MemoryQueryResponse(results=results, query=q, count=len(results))

    @router.post("", status_code=201)
    async def add_memory(entry: MemoryEntry, loop=Depends(_get_loop)):
        loop._memory.add_memory(entry.text, entry.metadata or None)
        return {"status": "added", "text": entry.text}

    @router.delete("")
    async def clear_memory(loop=Depends(_get_loop)):
        loop._memory.write_long_term("")
        return {"status": "cleared"}

    @router.get("/notes")
    async def get_notes(
        days: int = Query(3, ge=1, le=30),
        loop=Depends(_get_loop),
    ):
        notes = loop._memory.get_recent_notes(days)
        return {"notes": notes, "days": days}

    @router.post("/notes", status_code=201)
    async def add_note(entry: DailyNoteEntry, loop=Depends(_get_loop)):
        loop._memory.append_today(entry.text)
        return {"status": "added", "text": entry.text}

    return router


# ─────────────────────────────────────────────────────────────────────────────
# Lessons routes
# ─────────────────────────────────────────────────────────────────────────────

def _lessons_router():
    from fastapi import APIRouter
    router = APIRouter(prefix="/v1/lessons", tags=["lessons"])

    @router.get("", response_model=LessonsResponse)
    async def get_lessons(
        q:   str = Query("", description="Semantic search query"),
        n:   int = Query(10, ge=1, le=50),
        loop=Depends(_get_loop),
    ):
        if q:
            raw = loop._reflection.lessons_store.query(q, n=n)
            lessons = [LessonEntry(date="", content=text) for text in raw]
        else:
            pairs = loop._reflection.lessons_store._vs.get_all_lessons()[-n:] if (
                loop._reflection.lessons_store._vs
            ) else []
            lessons = [LessonEntry(date=d, content=t) for d, t in pairs]
        return LessonsResponse(lessons=lessons, count=len(lessons))

    return router


# ─────────────────────────────────────────────────────────────────────────────
# Skills routes
# ─────────────────────────────────────────────────────────────────────────────

def _skills_router():
    from fastapi import APIRouter
    router = APIRouter(prefix="/v1/skills", tags=["skills"])

    def _get_skills_mgr(loop=Depends(_get_loop)):
        from aria.agent.skills import SkillsManager
        return SkillsManager(loop._workspace)

    @router.get("", response_model=SkillsListResponse)
    async def list_skills(mgr=Depends(_get_skills_mgr)):
        names = mgr.list_skills()
        return SkillsListResponse(skills=names, count=len(names))

    @router.get("/{name}", response_model=SkillEntry)
    async def get_skill(name: str, mgr=Depends(_get_skills_mgr)):
        content = mgr.load_skill(name)
        if not content:
            raise HTTPException(status_code=404, detail=f"Skill '{name}' not found")
        return SkillEntry(name=name, content=content)

    @router.put("/{name}", status_code=201)
    async def save_skill(name: str, entry: SkillEntry, mgr=Depends(_get_skills_mgr)):
        mgr.save_skill(name, entry.content)
        mgr.reload()
        return {"status": "saved", "name": name}

    @router.delete("/{name}")
    async def delete_skill(name: str, mgr=Depends(_get_skills_mgr)):
        from pathlib import Path
        skill_path = Path(mgr._skills_dir) / f"{name}.md"
        if not skill_path.exists():
            raise HTTPException(status_code=404, detail=f"Skill '{name}' not found")
        skill_path.unlink()
        mgr.reload()
        return {"status": "deleted", "name": name}

    return router


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "aria.api.app:create_app",
        factory=True,
        host=os.getenv("ARIA_API_HOST", "0.0.0.0"),
        port=int(os.getenv("ARIA_API_PORT", "8765")),
        reload=os.getenv("ARIA_API_RELOAD", "false").lower() == "true",
        log_level="info",
    )
