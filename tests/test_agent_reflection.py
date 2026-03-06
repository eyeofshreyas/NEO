"""
tests/test_agent_reflection.py
Tests for the ReflectionEngine and LessonsStore.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from aria.agent.reflection import (
    ReflectionEngine,
    LessonsStore,
    TurnRecord,
    ToolError,
)
from aria.agent.tools.base import ToolResult
from aria.agent.tools.registry import ToolRegistry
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
    (ws / "skills").mkdir()
    return str(ws)


def _mock_llm(lesson: str = "Always check tool arguments before calling."):
    """Returns a mock LLM that returns a lesson on any call."""
    call_counter = [0]
    def _call(messages, tools):
        call_counter[0] += 1
        return {"content": lesson, "tool_calls": [], "finish_reason": "stop"}
    _call.call_count = call_counter
    return _call


# ---------------------------------------------------------------------------
# LessonsStore tests
# ---------------------------------------------------------------------------

class TestLessonsStore:
    def test_creates_lessons_file(self, tmp_workspace):
        store = LessonsStore(tmp_workspace)
        assert (Path(tmp_workspace) / "memory" / "LESSONS.md").exists()

    def test_append_and_read(self, tmp_workspace):
        store = LessonsStore(tmp_workspace)
        store.append("Never call the web_search tool without a query.")
        content = store.read()
        assert "Never call the web_search tool" in content

    def test_get_recent_limits(self, tmp_workspace):
        store = LessonsStore(tmp_workspace)
        for i in range(15):
            store.append(f"Lesson number {i}")
        recent = store.get_recent(max_lessons=5)
        assert recent.count("Lesson number") == 5

    def test_append_multiple_timestamps(self, tmp_workspace):
        store = LessonsStore(tmp_workspace)
        store.append("Lesson A")
        store.append("Lesson B")
        content = store.read()
        assert "Lesson A" in content
        assert "Lesson B" in content


# ---------------------------------------------------------------------------
# TurnRecord tests
# ---------------------------------------------------------------------------

class TestTurnRecord:
    def test_no_failures(self):
        turn = TurnRecord(user_message="hello", final_answer="Hi there!")
        assert not turn.has_failures

    def test_tool_error_triggers_failure(self):
        err = ToolError("web_search", {"query": "test"}, "API rate limited")
        turn = TurnRecord(user_message="hi", final_answer="ok", tool_errors=[err])
        assert turn.has_failures

    def test_max_iterations_triggers_failure(self):
        turn = TurnRecord(user_message="x", final_answer="done", hit_max_iterations=True)
        assert turn.has_failures

    def test_error_answer_triggers_failure(self):
        turn = TurnRecord(user_message="y", final_answer="I encountered an error: boom")
        assert turn.has_failures

    def test_limit_answer_triggers_failure(self):
        turn = TurnRecord(user_message="z", final_answer="I've reached my thinking limit for this task.")
        assert turn.has_failures


# ---------------------------------------------------------------------------
# ReflectionEngine tests
# ---------------------------------------------------------------------------

class TestReflectionEngine:
    def test_reflect_sync_returns_lesson(self, tmp_workspace):
        llm = _mock_llm("Use explicit file paths, not relative ones.")
        engine = ReflectionEngine(tmp_workspace, llm)
        err = ToolError("read_file", {"path": "../secret"}, "Path traversal blocked")
        turn = TurnRecord(user_message="read the file", final_answer="failed", tool_errors=[err])
        lesson = engine.reflect_sync(turn)
        assert lesson == "Use explicit file paths, not relative ones."

    def test_lesson_saved_to_file(self, tmp_workspace):
        llm = _mock_llm("Check workspace bounds before reading files.")
        engine = ReflectionEngine(tmp_workspace, llm)
        err = ToolError("read_file", {}, "Not found")
        turn = TurnRecord(user_message="read file", final_answer="error", tool_errors=[err])
        engine.reflect_sync(turn)
        content = (Path(tmp_workspace) / "memory" / "LESSONS.md").read_text()
        assert "Check workspace bounds" in content

    def test_get_lessons_context_empty(self, tmp_workspace):
        engine = ReflectionEngine(tmp_workspace, _mock_llm())
        ctx = engine.get_lessons_context()
        # No lessons yet → empty or header only
        assert isinstance(ctx, str)

    def test_get_lessons_context_after_lesson(self, tmp_workspace):
        llm = _mock_llm("Provide count argument to web_search.")
        engine = ReflectionEngine(tmp_workspace, llm)
        err = ToolError("web_search", {}, "No query provided")
        turn = TurnRecord(user_message="search", final_answer="error", tool_errors=[err])
        engine.reflect_sync(turn)
        ctx = engine.get_lessons_context()
        assert "Provide count argument" in ctx

    def test_no_reflection_on_clean_turn(self, tmp_workspace):
        llm = _mock_llm()
        engine = ReflectionEngine(tmp_workspace, llm, min_errors_to_reflect=1)
        clean_turn = TurnRecord(user_message="hi", final_answer="Hello!")
        engine.maybe_reflect(clean_turn)
        time.sleep(0.1)  # give async a moment
        # No lessons should be written for a clean turn
        content = (Path(tmp_workspace) / "memory" / "LESSONS.md").read_text()
        # Header file has no dated ## sections yet
        dated_sections = [line for line in content.splitlines() if line.startswith("## 20")]
        assert len(dated_sections) == 0, f"Expected no lessons, found: {dated_sections}"

    def test_failure_count_tracking(self, tmp_workspace):
        engine = ReflectionEngine(tmp_workspace, _mock_llm())
        engine.record_tool_error("web_search", {}, "timeout")
        engine.record_tool_error("web_search", {}, "timeout")
        engine.record_tool_error("exec", {}, "blocked")
        counts = engine.failure_counts
        assert counts["web_search"] == 2
        assert counts["exec"] == 1


# ---------------------------------------------------------------------------
# Integration: AgentLoop triggers reflection on tool error
# ---------------------------------------------------------------------------

class TestAgentLoopReflectionIntegration:
    def test_loop_records_tool_errors(self, tmp_workspace):
        """AgentLoop should record tool errors in the reflection engine."""
        from aria.agent.tools.base import Tool

        class _FailTool(Tool):
            @property
            def name(self): return "fail_tool"
            @property
            def description(self): return "Always fails"
            @property
            def parameters(self): return {"type": "object", "properties": {}}
            def execute(self, args): return ToolResult.error("deliberately failed")

        call_n = [0]
        def _llm(messages, tools):
            call_n[0] += 1
            if call_n[0] == 1:
                return {"content": "", "tool_calls": [
                    {"id": "c1", "name": "fail_tool", "arguments": "{}"}
                ], "finish_reason": "tool_calls"}
            return {"content": "Done despite error.", "tool_calls": [], "finish_reason": "stop"}

        registry = ToolRegistry()
        registry.register(_FailTool())
        loop = AgentLoop(
            workspace=tmp_workspace,
            registry=registry,
            llm_callable=_llm,
            max_iterations=3,
        )
        result = loop.run("trigger fail tool", session_key="err_test", no_history=True)
        # The loop should have completed and tracked the error
        assert "Done despite error" in result
        assert loop._reflection.failure_counts.get("fail_tool", 0) >= 1

    def test_lessons_injected_in_system_prompt(self, tmp_workspace):
        """After a lesson is saved, it should appear in the system prompt."""
        engine = ReflectionEngine(tmp_workspace, _mock_llm())
        engine.lessons_store.append("Always provide the 'query' argument to web_search.")

        captured_messages = []
        def _llm(messages, tools):
            captured_messages.extend(messages)
            return {"content": "ok", "tool_calls": [], "finish_reason": "stop"}

        registry = ToolRegistry()
        loop = AgentLoop(
            workspace=tmp_workspace,
            registry=registry,
            llm_callable=_llm,
            max_iterations=2,
        )
        # Manually inject the engine (to bypass async timing)
        loop._reflection = engine
        loop.run("hello", session_key="lesson_test", no_history=True)

        # Find the system message
        system_msgs = [m for m in captured_messages if m.get("role") == "system"]
        assert system_msgs, "No system message found"
        system_content = system_msgs[0]["content"]
        assert "query" in system_content or "web_search" in system_content
