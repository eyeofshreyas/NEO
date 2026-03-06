"""
tests/test_agent_loop.py
Unit tests for the ARIA agent loop (offline – mocked LLM).
"""
from __future__ import annotations

import json
import os
import tempfile
import pytest
from unittest.mock import MagicMock, patch

# Ensure project is importable
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from aria.agent.tools.base import Tool, ToolResult
from aria.agent.tools.registry import ToolRegistry
from aria.agent.memory_store import MarkdownMemoryStore
from aria.agent.session import SessionManager
from aria.agent.context import ContextBuilder
from aria.agent.loop import AgentLoop


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_workspace(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "memory").mkdir()
    (ws / "sessions").mkdir()
    return str(ws)


class _EchoTool(Tool):
    """Simple test tool that echoes its input."""
    @property
    def name(self): return "echo"
    @property
    def description(self): return "Echoes the input"
    @property
    def parameters(self):
        return {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
    def execute(self, args):
        return ToolResult.ok(f"Echo: {args.get('text', '')}")


def _make_loop(tmp_workspace, llm_callable):
    registry = ToolRegistry()
    registry.register(_EchoTool())
    return AgentLoop(
        workspace=tmp_workspace,
        registry=registry,
        llm_callable=llm_callable,
        max_iterations=5,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestToolResult:
    def test_ok(self):
        r = ToolResult.ok("hello")
        assert r.for_llm == "hello"
        assert not r.is_error

    def test_error(self):
        r = ToolResult.error("boom")
        assert r.is_error
        assert "boom" in r.for_llm

    def test_silent_ok(self):
        r = ToolResult.silent_ok("quiet")
        assert r.silent
        assert not r.is_error


class TestToolRegistry:
    def test_register_and_execute(self):
        registry = ToolRegistry()
        registry.register(_EchoTool())
        result = registry.execute("echo", {"text": "hi"})
        assert "Echo: hi" in result.for_llm

    def test_unknown_tool(self):
        registry = ToolRegistry()
        result = registry.execute("does_not_exist", {})
        assert result.is_error

    def test_openai_schemas(self):
        registry = ToolRegistry()
        registry.register(_EchoTool())
        schemas = registry.to_openai_schemas()
        assert len(schemas) == 1
        assert schemas[0]["function"]["name"] == "echo"


class TestMarkdownMemoryStore:
    def test_read_write_long_term(self, tmp_workspace):
        store = MarkdownMemoryStore(tmp_workspace)
        assert store.read_long_term() == ""
        store.write_long_term("# My Memory\n- Fact 1")
        assert "Fact 1" in store.read_long_term()

    def test_append_today(self, tmp_workspace):
        store = MarkdownMemoryStore(tmp_workspace)
        store.append_today("Did some work")
        notes = store.get_recent_notes(days=1)
        assert "Did some work" in notes

    def test_memory_context_combined(self, tmp_workspace):
        store = MarkdownMemoryStore(tmp_workspace)
        store.write_long_term("## Long term\n- remembered thing")
        store.append_today("Daily note entry")
        ctx = store.get_memory_context()
        assert "remembered thing" in ctx
        assert "Daily note entry" in ctx


class TestSessionManager:
    def test_add_and_get(self, tmp_workspace):
        sm = SessionManager(tmp_workspace)
        sm.add_message("test_session", "user", "hello")
        sm.add_message("test_session", "assistant", "world")
        history = sm.get_history("test_session")
        assert len(history) == 2
        assert history[0]["content"] == "hello"

    def test_save_and_load(self, tmp_workspace):
        sm = SessionManager(tmp_workspace)
        sm.add_message("persist", "user", "remember this")
        sm.save("persist")
        sm2 = SessionManager(tmp_workspace)
        history = sm2.get_history("persist")
        assert any("remember this" in m["content"] for m in history)

    def test_compress(self, tmp_workspace):
        sm = SessionManager(tmp_workspace)
        for i in range(10):
            sm.add_message("big", "user", f"msg {i}")
        sm.compress("big")
        assert len(sm.get_history("big")) < 10


class TestAgentLoop:
    def test_no_tool_calls_returns_content(self, tmp_workspace):
        """LLM responds directly without using tools."""
        def _llm(messages, tools):
            return {"content": "Hello from LLM!", "tool_calls": [], "finish_reason": "stop"}

        loop = _make_loop(tmp_workspace, _llm)
        result = loop.run("Hi there", session_key="test1", no_history=True)
        assert result == "Hello from LLM!"

    def test_tool_call_then_answer(self, tmp_workspace):
        """LLM calls echo tool, then gives final answer."""
        call_count = [0]

        def _llm(messages, tools):
            call_count[0] += 1
            if call_count[0] == 1:
                return {
                    "content": "",
                    "tool_calls": [{"id": "call_1", "name": "echo", "arguments": '{"text": "hello"}'}],
                    "finish_reason": "tool_calls",
                }
            return {"content": "Tool said: Echo: hello", "tool_calls": [], "finish_reason": "stop"}

        loop = _make_loop(tmp_workspace, _llm)
        result = loop.run("Echo hello", session_key="test2", no_history=True)
        assert result == "Tool said: Echo: hello"
        assert call_count[0] == 2

    def test_max_iterations_guard(self, tmp_workspace):
        """Loop terminates at max_iterations even if LLM keeps calling tools."""
        def _always_calls_tool(messages, tools):
            return {
                "content": "",
                "tool_calls": [{"id": "c", "name": "echo", "arguments": '{"text": "loop"}'}],
                "finish_reason": "tool_calls",
            }

        loop = _make_loop(tmp_workspace, _always_calls_tool)
        # Should not hang forever
        result = loop.run("Loop forever", session_key="test3", no_history=True)
        assert result is not None  # Just verify it terminates

    def test_history_is_saved(self, tmp_workspace):
        """After run(), messages are saved to session history."""
        def _llm(messages, tools):
            return {"content": "Remembered!", "tool_calls": [], "finish_reason": "stop"}

        loop = _make_loop(tmp_workspace, _llm)
        loop.run("Save this", session_key="save_test")
        history = loop.sessions.get_history("save_test")
        assert len(history) == 2  # user + assistant


class TestContextBuilder:
    def test_build_includes_user_message(self, tmp_workspace):
        builder = ContextBuilder(tmp_workspace)
        messages = builder.build("Hello world")
        assert any(m.get("content") == "Hello world" for m in messages)

    def test_system_message_present(self, tmp_workspace):
        builder = ContextBuilder(tmp_workspace)
        messages = builder.build("test")
        assert messages[0]["role"] == "system"

    def test_memory_injected(self, tmp_workspace):
        builder = ContextBuilder(tmp_workspace)
        messages = builder.build("test", memory_context="## Memory\n- important fact")
        system_content = messages[0]["content"]
        assert "important fact" in system_content

    def test_identity_file_injected(self, tmp_workspace):
        import pathlib
        pathlib.Path(tmp_workspace, "IDENTITY.md").write_text("# I am TestBot")
        builder = ContextBuilder(tmp_workspace)
        messages = builder.build("hi")
        system_content = messages[0]["content"]
        assert "TestBot" in system_content
