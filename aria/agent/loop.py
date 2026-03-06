"""
aria/agent/loop.py
AgentLoop: the core agentic reasoning engine for ARIA.
Ported from PicoClaw's pkg/agent/loop.go (MIT License) – rewritten in Python.

Architecture:
  user_message
    → ContextBuilder.build() → [system + lessons + memory + history + user]
    → LLM call (with tool definitions, cached if possible)
    → if tool_calls: execute ALL tools in parallel, append results, loop
    → if no tool_calls: return final answer
    → max_iterations guard prevents infinite loops
    → context overflow → SessionManager.compress() + retry
    → rate-limit/transient errors → exponential backoff + retry
    → tool errors / max-iter → ReflectionEngine generates lesson → LESSONS.md
    → lessons injected into next turn’s system prompt (continuous self-improvement)
"""
from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from .cache import ResponseCache
from .context import ContextBuilder
from .memory_store import MarkdownMemoryStore
from .reflection import ReflectionEngine, TurnRecord
from .session import SessionManager
from .tools.base import ToolResult
from .tools.registry import ToolRegistry

logger = logging.getLogger("aria.agent.loop")

# ─────────────────────────────────────────────────────────────────────────────
# LLM provider adapters
# ─────────────────────────────────────────────────────────────────────────────

def _call_openai(
    client: Any,
    model: str,
    messages: list[dict],
    tools: list[dict],
    temperature: float,
) -> dict:
    """Call OpenAI chat completions. Returns normalized response dict."""
    kwargs: dict = {"model": model, "messages": messages, "temperature": temperature}
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    response = client.chat.completions.create(**kwargs)
    choice = response.choices[0]
    msg = choice.message
    return {
        "content": msg.content or "",
        "tool_calls": [
            {
                "id": tc.id,
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            }
            for tc in (msg.tool_calls or [])
        ],
        "finish_reason": choice.finish_reason,
    }


def _call_anthropic(
    client: Any,
    model: str,
    messages: list[dict],
    tools: list[dict],
    temperature: float,
) -> dict:
    """Call Anthropic messages API. Returns normalized response dict."""
    # Anthropic requires system as separate field
    system_content = ""
    anthropic_messages = []
    for m in messages:
        if m["role"] == "system":
            system_content = m["content"]
        else:
            anthropic_messages.append(m)

    kwargs: dict = {
        "model": model,
        "messages": anthropic_messages,
        "max_tokens": 4096,
        "temperature": temperature,
    }
    if system_content:
        kwargs["system"] = system_content
    if tools:
        # Convert OpenAI tool schema → Anthropic tool schema
        anthropic_tools = []
        for t in tools:
            fn = t.get("function", t)
            anthropic_tools.append({
                "name": fn["name"],
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
            })
        kwargs["tools"] = anthropic_tools

    response = client.messages.create(**kwargs)
    content_text = ""
    tool_calls = []
    for block in response.content:
        if hasattr(block, "text"):
            content_text += block.text
        elif hasattr(block, "type") and block.type == "tool_use":
            tool_calls.append({
                "id": block.id,
                "name": block.name,
                "arguments": json.dumps(block.input) if isinstance(block.input, dict) else block.input,
            })
    return {
        "content": content_text,
        "tool_calls": tool_calls,
        "finish_reason": response.stop_reason,
    }


def _call_google(
    client: Any,
    model: str,
    messages: list[dict],
    tools: list[dict],
    temperature: float,
) -> dict:
    """Call Google Gemini via the google-generativeai SDK."""
    import google.generativeai as genai  # type: ignore[import]

    # Convert messages to Gemini ContentsType (skip system → inject as first user turn)
    system_parts = []
    contents = []
    for m in messages:
        role = m["role"]
        content = m.get("content", "")
        if role == "system":
            system_parts.append(content)
        elif role == "user":
            contents.append({"role": "user", "parts": [content]})
        elif role == "assistant":
            parts = []
            if content:
                parts.append(content)
            if m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    parts.append({"function_call": {"name": tc["name"], "args": json.loads(tc["arguments"])}})
            contents.append({"role": "model", "parts": parts})
        elif role == "tool":
            contents.append({
                "role": "user",
                "parts": [{
                    "function_response": {
                        "name": m.get("name", "tool"),
                        "response": {"result": content},
                    }
                }],
            })

    system_instruction = "\n\n".join(system_parts) if system_parts else None
    gemini_tools = None
    if tools:
        from google.generativeai.types import FunctionDeclaration, Tool as GeminiTool  # type: ignore[import]
        decls = []
        for t in tools:
            fn = t.get("function", t)
            decls.append(FunctionDeclaration(
                name=fn["name"],
                description=fn.get("description", ""),
                parameters=fn.get("parameters", {}),
            ))
        gemini_tools = [GeminiTool(function_declarations=decls)]

    gemini_model = genai.GenerativeModel(
        model_name=model,
        system_instruction=system_instruction,
        tools=gemini_tools,
    )
    gen_config = genai.GenerationConfig(temperature=temperature)
    response = gemini_model.generate_content(contents, generation_config=gen_config)

    candidates = response.candidates
    if not candidates:
        return {"content": "", "tool_calls": [], "finish_reason": "error"}

    content_text = ""
    tool_calls = []
    for part in candidates[0].content.parts:
        if hasattr(part, "text") and part.text:
            content_text += part.text
        if hasattr(part, "function_call") and part.function_call:
            tool_calls.append({
                "id": part.function_call.name,
                "name": part.function_call.name,
                "arguments": json.dumps(dict(part.function_call.args)),
            })
    return {
        "content": content_text,
        "tool_calls": tool_calls,
        "finish_reason": str(candidates[0].finish_reason),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Agent Loop
# ─────────────────────────────────────────────────────────────────────────────

class AgentLoop:
    """Autonomous tool-calling agent loop for ARIA.

    Usage:
        loop = AgentLoop.from_env(workspace="/path/to/workspace")
        response = loop.run("What's the weather in Bangalore?")
    """

    DEFAULT_MAX_ITERATIONS = 20
    _RATE_LIMIT_KEYWORDS = ("rate limit", "rate_limit", "429", "too many requests", "retry")
    _CONTEXT_OVERFLOW_KEYWORDS = ("context", "length", "token", "maximum")

    def __init__(
        self,
        *,
        workspace: str,
        registry: ToolRegistry,
        llm_callable: Callable[[list[dict], list[dict]], dict],
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        context_window: int = 128_000,
        auto_save_sessions: bool = True,
        parallel_tools: bool = True,
        max_workers: int = 6,
        cache_ttl: int = 0,           # 0 = disabled, >0 = seconds
        retry_max: int = 3,
        skills: list[str] | None = None,  # skill names to always inject
        on_tool_start: Callable[[str, dict], None] | None = None,
        on_tool_end: Callable[[str, ToolResult], None] | None = None,
    ) -> None:
        self._workspace = workspace
        self.registry = registry
        self._llm = llm_callable
        self.max_iterations = max_iterations
        self.context_window = context_window
        self.auto_save = auto_save_sessions
        self.parallel_tools = parallel_tools
        self.max_workers = max_workers
        self.retry_max = retry_max
        self._active_skills = skills or []
        self.on_tool_start = on_tool_start
        self.on_tool_end = on_tool_end

        self._memory = MarkdownMemoryStore(workspace)
        self._sessions = SessionManager(workspace)
        self._ctx_builder = ContextBuilder(workspace)
        self._cache = ResponseCache(ttl=cache_ttl) if cache_ttl > 0 else None
        self._reflection = ReflectionEngine(workspace, llm_callable)

        # Lazy-load skills manager to avoid circular imports
        self._skills_mgr: Any = None

        self._summarizing: set[str] = set()
        self._summarize_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Main entry-point
    # ------------------------------------------------------------------

    def run(
        self,
        user_message: str,
        session_key: str = "default",
        no_history: bool = False,
        extra_instructions: str = "",
        send_response: bool = True,
    ) -> str:
        """Run the agent loop for a user message.

        Args:
            user_message:       The input text from the user.
            session_key:        Session identifier (unique per conversation/user).
            no_history:         If True, ignore saved history (useful for heartbeat tasks).
            extra_instructions: Extra system prompt text to inject.
            send_response:      (Future) whether to push response to a channel.
        Returns:
            The final assistant response string.
        """
        if no_history:
            history: list[dict] = []
            summary = ""
        else:
            history = self._sessions.get_history(session_key)
            summary = self._sessions.get_summary(session_key)

        # Semantic memory retrieval: only memories relevant to this turn
        memory_ctx = self._memory.get_memory_context(query=user_message)

        # Inject lessons from past mistakes (semantically relevant to this turn)
        lessons = self._reflection.get_lessons_context(query=user_message)
        if lessons:
            extra_instructions = (extra_instructions + "\n\n" + lessons).strip() if extra_instructions else lessons

        # Inject skills into extra_instructions
        skills_content = self._get_skills_content()
        if skills_content:
            if extra_instructions:
                extra_instructions = extra_instructions + "\n\n" + skills_content
            else:
                extra_instructions = skills_content

        messages = self._ctx_builder.build(
            user_message,
            history=history,
            summary=summary,
            memory_context=memory_ctx,
            extra_instructions=extra_instructions,
        )
        tool_schemas = self.registry.to_openai_schemas()

        result, used_iterations = self._run_iterations(messages, tool_schemas, session_key)

        if not no_history:
            self._sessions.add_message(session_key, "user", user_message)
            self._sessions.add_message(session_key, "assistant", result)
            if self.auto_save:
                self._sessions.save(session_key)
            self._maybe_summarize_async(session_key)

        return result

    # ------------------------------------------------------------------
    # Stream variant
    # ------------------------------------------------------------------

    def run_stream(
        self,
        user_message: str,
        session_key: str = "default",
        no_history: bool = False,
        extra_instructions: str = "",
    ) -> Iterator[str]:
        """Run the agent loop and yield text chunks as they arrive.

        NOTE: tool execution is still blocking; only the final LLM answer streams.
        The simplest way is to call run() in a thread and yield from a queue.
        For now this just delegates to run() and yields the whole answer.
        """
        response = self.run(user_message, session_key, no_history, extra_instructions)
        # Yield in ~100-char chunks to keep caller interface consistent
        chunk_size = 80
        for i in range(0, len(response), chunk_size):
            yield response[i : i + chunk_size]

    # ------------------------------------------------------------------
    # Heartbeat (no history, fire-and-forget)
    # ------------------------------------------------------------------

    def run_heartbeat(self, content: str) -> str:
        """Run a heartbeat/scheduled task without loading session history."""
        try:
            return self.run(content, session_key="heartbeat", no_history=True)
        except Exception as exc:
            logger.error("Heartbeat failed: %s", exc)
            return ""

    # ------------------------------------------------------------------
    # Core iteration loop
    # ------------------------------------------------------------------

    def _run_iterations(
        self,
        messages: list[dict],
        tool_schemas: list[dict],
        session_key: str,
    ) -> tuple[str, int]:
        tool_errors: list = []
        hit_max = False
        final_content = ""
        for iteration in range(1, self.max_iterations + 1):
            logger.debug("Iteration %d/%d", iteration, self.max_iterations)
            try:
                response = self._llm_call_with_retry(messages, tool_schemas)
            except Exception as exc:  # noqa: BLE001
                err_str = str(exc).lower()
                if any(kw in err_str for kw in self._CONTEXT_OVERFLOW_KEYWORDS):
                    logger.warning("Context overflow detected — compressing session %s", session_key)
                    self._sessions.compress(session_key)
                    history = self._sessions.get_history(session_key)
                    messages = [messages[0]] + [m for m in messages[1:] if m.get("role") == "tool"] + history
                    continue
                logger.exception("LLM call failed on iteration %d", iteration)
                return f"I encountered an error: {exc}", iteration

            tool_calls = response.get("tool_calls", [])
            content = response.get("content", "")

            if not tool_calls:
                final_content = content
                logger.debug("No tool calls — final answer after %d iteration(s)", iteration)
                break

            # Build the assistant message that contains the tool_calls
            assistant_msg: dict = {"role": "assistant", "content": content or None}
            assistant_msg["tool_calls"] = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": tc["arguments"]
                        if isinstance(tc["arguments"], str)
                        else json.dumps(tc["arguments"]),
                    },
                }
                for tc in tool_calls
            ]
            messages.append(assistant_msg)

            # Execute tools — parallel if enabled and multiple calls
            if self.parallel_tools and len(tool_calls) > 1:
                tool_results = self._execute_tools_parallel(tool_calls)
            else:
                tool_results = self._execute_tools_sequential(tool_calls)

            for tc, tool_result in tool_results:
                # Track errors for reflection
                if tool_result.is_error:
                    err_rec = self._reflection.record_tool_error(
                        tc["name"],
                        json.loads(tc.get("arguments", "{}")) if isinstance(tc.get("arguments"), str) else tc.get("arguments", {}),
                        tool_result.for_llm,
                    )
                    tool_errors.append(err_rec)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": tc["name"],
                    "content": tool_result.for_llm,
                })

        else:
            logger.warning("Max iterations (%d) reached for session %s", self.max_iterations, session_key)
            final_content = final_content or "I've reached my thinking limit for this task."
            hit_max = True

        # Async reflection: did this turn have failures?
        turn_record = TurnRecord(
            user_message=messages[-1].get("content", "") if messages else "",
            final_answer=final_content,
            tool_errors=tool_errors,
            hit_max_iterations=hit_max,
        )
        self._reflection.maybe_reflect(turn_record)

        return final_content, self.max_iterations

    # ------------------------------------------------------------------
    # LLM call with retry + exponential backoff
    # ------------------------------------------------------------------

    def _llm_call_with_retry(self, messages: list[dict], tool_schemas: list[dict]) -> dict:
        """Call the LLM with automatic retry and exponential backoff."""
        # Check cache first
        cache_key: str | None = None
        if self._cache is not None:
            cache_key = self._cache.make_key(messages, tool_schemas)
            cached = self._cache.get(cache_key)
            if cached is not None:
                logger.debug("LLM response served from cache")
                return cached

        last_exc: Exception | None = None
        for attempt in range(self.retry_max):
            try:
                result = self._llm(messages, tool_schemas)
                if cache_key and self._cache is not None:
                    # Only cache "final" (no-tool-call) responses
                    if not result.get("tool_calls"):
                        self._cache.set(cache_key, result)
                return result
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                err_str = str(exc).lower()
                is_rate_limit = any(kw in err_str for kw in self._RATE_LIMIT_KEYWORDS)
                if not is_rate_limit or attempt == self.retry_max - 1:
                    raise
                # Exponential backoff with jitter
                wait = (2 ** attempt) + random.uniform(0, 1)
                logger.warning(
                    "Rate limit hit (attempt %d/%d) — retrying in %.1fs",
                    attempt + 1, self.retry_max, wait,
                )
                time.sleep(wait)

        raise last_exc or RuntimeError("LLM call failed after retries")

    # ------------------------------------------------------------------
    # Parallel and sequential tool execution
    # ------------------------------------------------------------------

    def _execute_tools_parallel(
        self,
        tool_calls: list[dict],
    ) -> list[tuple[dict, ToolResult]]:
        """Execute all tool calls concurrently using a thread pool."""
        results: list[tuple[dict, ToolResult]] = [None] * len(tool_calls)  # type: ignore[list-item]

        def _run(index: int, tc: dict) -> tuple[int, dict, ToolResult]:
            name = tc["name"]
            args_raw = tc.get("arguments", "{}")
            try:
                args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            except json.JSONDecodeError:
                args = {}
            if self.on_tool_start:
                try:
                    self.on_tool_start(name, args)
                except Exception:
                    pass
            result = self.registry.execute(name, args)
            if self.on_tool_end:
                try:
                    self.on_tool_end(name, result)
                except Exception:
                    pass
            return index, tc, result

        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(tool_calls))) as executor:
            futures = [
                executor.submit(_run, i, tc)
                for i, tc in enumerate(tool_calls)
            ]
            for future in as_completed(futures):
                idx, tc, result = future.result()
                results[idx] = (tc, result)

        return results

    def _execute_tools_sequential(
        self,
        tool_calls: list[dict],
    ) -> list[tuple[dict, ToolResult]]:
        """Execute tool calls one at a time (fallback / single-tool path)."""
        output = []
        for tc in tool_calls:
            name = tc["name"]
            args_raw = tc.get("arguments", "{}")
            try:
                args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            except json.JSONDecodeError:
                args = {}
            if self.on_tool_start:
                try:
                    self.on_tool_start(name, args)
                except Exception:
                    pass
            result = self.registry.execute(name, args)
            if self.on_tool_end:
                try:
                    self.on_tool_end(name, result)
                except Exception:
                    pass
            output.append((tc, result))
        return output

    # ------------------------------------------------------------------
    # Skills helper
    # ------------------------------------------------------------------

    def _get_skills_content(self) -> str:
        if self._skills_mgr is None:
            try:
                from .skills import SkillsManager
                self._skills_mgr = SkillsManager(self._workspace)
            except Exception:
                return ""
        try:
            return self._skills_mgr.get_all_skills_content(self._active_skills or None)
        except Exception:
            return ""

    # ------------------------------------------------------------------
    # Background summarization
    # ------------------------------------------------------------------

    def _maybe_summarize_async(self, session_key: str) -> None:
        if not self._sessions.should_summarize(session_key, self.context_window):
            return
        with self._summarize_lock:
            if session_key in self._summarizing:
                return
            self._summarizing.add(session_key)

        def _do_summarize() -> None:
            try:
                self._summarize_session(session_key)
            except Exception as exc:
                logger.error("Background summarization failed for %s: %s", session_key, exc)
            finally:
                with self._summarize_lock:
                    self._summarizing.discard(session_key)

        t = threading.Thread(target=_do_summarize, daemon=True, name=f"summarize-{session_key}")
        t.start()

    def _summarize_session(self, session_key: str) -> None:
        history = self._sessions.get_history(session_key)
        if not history:
            return
        history_text = "\n".join(
            f"{m['role'].upper()}: {m.get('content','')}" for m in history[-40:]
        )
        prompt = (
            "You are a conversation summarizer. Summarize the following conversation "
            "concisely so the key context is preserved:\n\n" + history_text
        )
        try:
            response = self._llm(
                [{"role": "user", "content": prompt}],
                [],  # no tools for summarization
            )
            summary = response.get("content", "")
            if summary:
                self._sessions.set_summary(session_key, summary)
                self._sessions.clear(session_key)
                self._sessions.save(session_key)
                logger.info("Session %s summarized (%d chars)", session_key, len(summary))
        except Exception as exc:
            logger.error("Failed to summarize session %s: %s", session_key, exc)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def memory(self) -> MarkdownMemoryStore:
        return self._memory

    @property
    def sessions(self) -> SessionManager:
        return self._sessions

    # ------------------------------------------------------------------
    # Factory helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_brain(
        cls,
        brain: Any,
        workspace: str,
        registry: ToolRegistry,
        model_name: str = "gpt-4o",
        **kwargs: Any,
    ) -> "AgentLoop":
        """Build an AgentLoop using ARIA's existing AriaBrain as the LLM backend.

        The brain must have `get_llm(model_name)` returning a LangChain-compatible LLM.
        """
        from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
        try:
            from langchain_core.messages import ToolMessage, AIMessage as LCAIMessage
        except ImportError:
            ToolMessage = None  # type: ignore[assignment, misc]

        def _langchain_call(messages: list[dict], tool_schemas: list[dict]) -> dict:
            llm = brain.get_llm(model_name)
            if llm is None:
                raise RuntimeError("No LLM available from AriaBrain")

            # Convert to LangChain messages
            lc_messages = []
            for m in messages:
                role = m["role"]
                content = m.get("content") or ""
                if role == "system":
                    lc_messages.append(SystemMessage(content=content))
                elif role == "user":
                    lc_messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    lc_messages.append(AIMessage(content=content))
                # tool messages: skip for LangChain simple path

            # Bind tools if supported
            if tool_schemas:
                try:
                    llm_with_tools = llm.bind_tools(tool_schemas)
                    response = llm_with_tools.invoke(lc_messages)
                except (AttributeError, NotImplementedError):
                    response = llm.invoke(lc_messages)
            else:
                response = llm.invoke(lc_messages)

            content = getattr(response, "content", "") or ""
            # Extract tool calls from LangChain AIMessage
            tool_calls = []
            if hasattr(response, "tool_calls") and response.tool_calls:
                for tc in response.tool_calls:
                    tool_calls.append({
                        "id": tc.get("id", tc.get("name", "")),
                        "name": tc.get("name", ""),
                        "arguments": json.dumps(tc.get("args", {})),
                    })
            return {"content": content, "tool_calls": tool_calls, "finish_reason": "stop"}

        return cls(
            workspace=workspace,
            registry=registry,
            llm_callable=_langchain_call,
            **kwargs,
        )

    @classmethod
    def from_openai(
        cls,
        api_key: str,
        workspace: str,
        registry: ToolRegistry,
        model: str = "gpt-4o",
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> "AgentLoop":
        """Build an AgentLoop using the OpenAI SDK directly."""
        from openai import OpenAI  # type: ignore[import]
        client = OpenAI(api_key=api_key)

        def _call(messages: list[dict], tool_schemas: list[dict]) -> dict:
            return _call_openai(client, model, messages, tool_schemas, temperature)

        return cls(workspace=workspace, registry=registry, llm_callable=_call, **kwargs)

    @classmethod
    def from_anthropic(
        cls,
        api_key: str,
        workspace: str,
        registry: ToolRegistry,
        model: str = "claude-3-5-sonnet-20241022",
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> "AgentLoop":
        """Build an AgentLoop using the Anthropic SDK directly."""
        from anthropic import Anthropic  # type: ignore[import]
        client = Anthropic(api_key=api_key)

        def _call(messages: list[dict], tool_schemas: list[dict]) -> dict:
            return _call_anthropic(client, model, messages, tool_schemas, temperature)

        return cls(workspace=workspace, registry=registry, llm_callable=_call, **kwargs)
