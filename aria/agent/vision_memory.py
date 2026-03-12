"""
aria/agent/vision_memory.py

VisionMemory: Learns from past VisionAgent runs to improve accuracy over time.

Stores:
  - Lessons: what actions worked/failed for each goal pattern
  - Coordinate corrections: when OCR finds elements at different positions
  - App-specific tips: patterns discovered during execution (e.g., "Enter > click send")
  - Action sequences: replayable step-by-step sequences from successful runs

Goals are NORMALIZED before matching:
  - Contact names, file names, URLs are replaced with placeholders
  - "call shreyas on whatsapp" → "call [PERSON] on whatsapp"
  - This means learning to call Shreyas teaches the agent to call ANYONE
"""
from __future__ import annotations

import json
import os
import re
import logging
import time
from dataclasses import dataclass, asdict
from typing import Any, Optional
from difflib import SequenceMatcher

logger = logging.getLogger("aria.agent.vision_memory")


@dataclass
class VisionLesson:
    """A single lesson learned from a VisionAgent run."""
    goal: str                    # original goal text
    goal_pattern: str            # normalized goal (names removed)
    app: str                     # detected app (e.g., "whatsapp")
    success: bool                # did the run succeed?
    total_steps: int             # total steps taken
    timestamp: float             # Unix epoch
    working_actions: list        # actions that successfully changed the screen
    failed_actions: list         # actions that had no effect
    escape_strategies_used: list # which escape strategies fired
    key_lesson: str              # auto-generated lesson text
    coordinate_corrections: dict # element -> {expected: (x,y), actual: (x,y)}
    action_sequence: list        # full step-by-step sequence for replay


class VisionMemory:
    """
    Learns from past VisionAgent runs. Persists to vision_memory.json.

    Usage:
        memory = VisionMemory()

        # Before run: get relevant lessons
        lessons = memory.recall(goal)

        # After run: save what was learned
        memory.learn(goal, steps, success, app)
    """

    MAX_LESSONS = 200  # keep last N lessons (rolling window)

    def __init__(self, storage_path: str = None):
        if storage_path:
            self.storage_path = storage_path
        else:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            data_dir = os.path.join(base_dir, "backend", "data")
            os.makedirs(data_dir, exist_ok=True)
            self.storage_path = os.path.join(data_dir, "vision_memory.json")

        self._data: dict = self._load()
        logger.info("🧠 VisionMemory loaded: %d lessons", len(self._data.get("lessons", [])))

    # ------------------------------------------------------------------
    # Goal normalization — strip names/values for pattern matching
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_goal(goal: str) -> str:
        """
        Normalize a goal by replacing specific names/values with placeholders.
        This lets "call shreyas on whatsapp" match "call vedant on whatsapp".
        """
        g = goal.lower().strip()

        # Replace quoted strings: "hello world" → [MESSAGE]
        g = re.sub(r'"[^"]*"', '[MESSAGE]', g)
        g = re.sub(r"'[^']*'", '[MESSAGE]', g)

        # Replace common patterns with placeholders
        # "send/call/message [to] <PERSON> on/in <APP>"
        g = re.sub(
            r'\b(send|call|message|msg|text|email|chat|write|contact|ring|video call|voice call)'
            r'\s+(?:a\s+(?:message|msg)\s+)?(?:to\s+)?(\w+)\s+(on|in|via|using|through)',
            r'\1 [PERSON] \3',
            g
        )

        # "to <PERSON>" at end: "send hello to shreyas" → "send hello to [PERSON]"
        g = re.sub(r'\bto\s+(\w+)\s*$', 'to [PERSON]', g)

        # "saying/with <MESSAGE>" patterns
        g = re.sub(r'\b(saying|with message|with text)\s+\S+.*$', r'\1 [MESSAGE]', g)

        # URLs
        g = re.sub(r'https?://\S+', '[URL]', g)

        # File paths
        g = re.sub(r'[A-Za-z]:\\[\w\\]+', '[PATH]', g)
        g = re.sub(r'/[\w/]+\.\w+', '[PATH]', g)

        # Numbers (but keep common ones like "50%" or "30 minutes")
        g = re.sub(r'\b\d{4,}\b', '[NUMBER]', g)

        return g.strip()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> dict:
        """Load memory from disk."""
        if not os.path.exists(self.storage_path):
            return {"lessons": [], "layout_corrections": {}, "app_tips": {}}
        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning("Failed to load vision memory: %s", e)
            return {"lessons": [], "layout_corrections": {}, "app_tips": {}}

    def _save(self):
        """Save memory to disk."""
        try:
            with open(self.storage_path, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error("Failed to save vision memory: %s", e)

    # ------------------------------------------------------------------
    # Learning: called after each VisionAgent run
    # ------------------------------------------------------------------

    def learn(self, goal: str, steps: list, success: bool, app: str = ""):
        """
        Analyze a completed run and extract lessons.

        Args:
            goal: the goal text
            steps: list of VisionStep objects from the run
            success: whether the goal was achieved
            app: detected app name (if any)
        """
        working_actions = []
        failed_actions = []
        escape_strategies = []
        coord_corrections = {}
        action_sequence = []  # full step-by-step for replay

        for step in steps:
            step_dict = {
                "step": step.step_num,
                "action": step.action,
                "params": step.params,
            }

            # Build replayable sequence (skip screenshots and failed actions)
            if step.action not in ("screenshot", "done"):
                is_failed = False
                if hasattr(step, "message") and step.message:
                    msg = step.message.lower()
                    is_failed = "screen did not change" in msg or "not found" in msg
                if not is_failed:
                    action_sequence.append({
                        "action": step.action,
                        "params": step.params,
                        "thought": step.thought[:80] if hasattr(step, "thought") else "",
                    })

            if hasattr(step, "message") and step.message:
                msg = step.message

                if "screen did not change" in msg.lower() or "not found" in msg.lower():
                    failed_actions.append(step_dict)
                else:
                    working_actions.append(step_dict)

                if "escape" in msg.lower() or "stuck" in msg.lower():
                    escape_strategies.append(step_dict)

                if "click_text" in step.action and "at (" in msg:
                    pos_match = re.search(r'at \((\d+),\s*(\d+)\)', msg)
                    text_match = re.search(r"'([^']+)'", msg)
                    if pos_match and text_match:
                        found_text = text_match.group(1)
                        found_x, found_y = int(pos_match.group(1)), int(pos_match.group(2))
                        coord_corrections[found_text] = {
                            "actual_x": found_x, "actual_y": found_y
                        }
            else:
                if step.success:
                    working_actions.append(step_dict)
                else:
                    failed_actions.append(step_dict)

        # Generate key lesson
        key_lesson = self._generate_lesson(goal, success, working_actions,
                                            failed_actions, escape_strategies)

        # Normalize goal for pattern matching
        goal_pattern = self._normalize_goal(goal)

        lesson = VisionLesson(
            goal=goal,
            goal_pattern=goal_pattern,
            app=app,
            success=success,
            total_steps=len(steps),
            timestamp=time.time(),
            working_actions=working_actions[-5:],
            failed_actions=failed_actions[-5:],
            escape_strategies_used=escape_strategies,
            key_lesson=key_lesson,
            coordinate_corrections=coord_corrections,
            action_sequence=action_sequence[-10:],  # last 10 steps for replay
        )

        # Store lesson
        lessons = self._data.setdefault("lessons", [])
        lessons.append(asdict(lesson))

        if len(lessons) > self.MAX_LESSONS:
            self._data["lessons"] = lessons[-self.MAX_LESSONS:]

        # Store app-specific tips
        if app and key_lesson:
            app_tips = self._data.setdefault("app_tips", {})
            tips_list = app_tips.setdefault(app, [])
            if key_lesson not in tips_list:
                tips_list.append(key_lesson)
                if len(tips_list) > 20:
                    app_tips[app] = tips_list[-20:]

        if coord_corrections:
            corrections = self._data.setdefault("layout_corrections", {})
            app_corrections = corrections.setdefault(app or "unknown", {})
            app_corrections.update(coord_corrections)

        self._save()
        logger.info(
            "📚 Learned from run: goal='%s' pattern='%s' success=%s steps=%d",
            goal[:40], goal_pattern[:40], success, len(steps),
        )

    def _generate_lesson(self, goal: str, success: bool,
                         working: list, failed: list,
                         escapes: list) -> str:
        """Auto-generate a concise lesson from the run results."""
        parts = []

        if success:
            if len(working) > 0:
                action_types = list(set(a["action"] for a in working))
                parts.append(f"SUCCESS using: {', '.join(action_types)}")
        else:
            parts.append("FAILED")

        if failed:
            failed_types = list(set(a["action"] for a in failed))
            parts.append(f"these didn't work: {', '.join(failed_types)}")

        if escapes:
            escape_types = list(set(a.get("action", "?") for a in escapes))
            parts.append(f"needed escape via: {', '.join(escape_types)}")

        click_fails = [a for a in failed if a["action"] == "click"]
        click_text_works = [a for a in working if a["action"] == "click_text"]
        if click_fails and click_text_works:
            parts.append("click_text was more reliable than click")

        enter_works = [a for a in working
                       if a["action"] == "press" and a.get("params", {}).get("key") == "enter"]
        send_fails = [a for a in failed
                      if "send" in str(a.get("params", {})).lower()]
        if enter_works and send_fails:
            parts.append("pressing Enter worked better than clicking send button")

        return "; ".join(parts) if parts else "no specific lesson"

    # ------------------------------------------------------------------
    # Recall: called before each VisionAgent run
    # ------------------------------------------------------------------

    def recall(self, goal: str, max_lessons: int = 3) -> str:
        """
        Find relevant lessons from past runs and return as prompt context.
        Uses normalized pattern matching for generalization.

        "call vedant on whatsapp" matches lessons from "call shreyas on whatsapp"
        because both normalize to "call [PERSON] on whatsapp".

        Args:
            goal: the new goal text
            max_lessons: max number of lessons to return

        Returns:
            A formatted string to inject into the vision prompt,
            including action sequences from successful runs.
        """
        lessons = self._data.get("lessons", [])
        if not lessons:
            return ""

        goal_lc = goal.lower()
        goal_pattern = self._normalize_goal(goal)

        # Score each lesson by similarity
        scored = []
        for lesson in lessons:
            # Primary: match on normalized pattern (ignores names)
            lesson_pattern = lesson.get("goal_pattern", self._normalize_goal(lesson["goal"]))
            pattern_sim = SequenceMatcher(None, goal_pattern, lesson_pattern).ratio()

            # Secondary: raw goal match
            raw_sim = SequenceMatcher(None, goal_lc, lesson["goal"].lower()).ratio()

            # Use the BETTER score (pattern match is usually much better)
            sim = max(pattern_sim, raw_sim)

            # Boost for same app
            if lesson.get("app") and lesson["app"].lower() in goal_lc:
                sim += 0.15

            # Boost successful runs (learn from wins, not losses)
            if lesson.get("success"):
                sim += 0.1

            scored.append((sim, lesson))

        # Sort by similarity
        scored.sort(key=lambda x: x[0], reverse=True)

        # Filter: only lessons with >50% similarity
        relevant = [(sim, l) for sim, l in scored if sim > 0.5][:max_lessons]

        if not relevant:
            return ""

        # Format for prompt injection
        lines = ["\n== LESSONS FROM PAST RUNS (follow these closely!) =="]

        for sim, lesson in relevant:
            status = "✅" if lesson["success"] else "❌"
            lines.append(f"\n{status} Past: \"{lesson['goal'][:60]}\" ({lesson['total_steps']} steps, {sim:.0%} match)")
            lines.append(f"   Lesson: {lesson['key_lesson']}")

            # Show what failed (avoid)
            if lesson.get("failed_actions"):
                failed_summary = ", ".join(
                    f"{a['action']}({a.get('params',{})})"
                    for a in lesson["failed_actions"][:3]
                )
                lines.append(f"   ❌ Avoid: {failed_summary}")

            # Show what worked (use)
            if lesson.get("working_actions"):
                worked_summary = ", ".join(
                    f"{a['action']}"
                    for a in lesson["working_actions"][:3]
                )
                lines.append(f"   ✅ Use: {worked_summary}")

            # Show replayable action sequence from successful runs
            if lesson.get("success") and lesson.get("action_sequence"):
                lines.append(f"   🔄 REPLAY THESE STEPS (adapt names as needed):")
                for i, step in enumerate(lesson["action_sequence"][:8], 1):
                    p = step.get("params", {})
                    p_str = json.dumps(p) if p else "{}"
                    lines.append(f"      {i}. {step['action']} {p_str}")

        # Add app-specific accumulated tips
        goal_apps = []
        app_tips = self._data.get("app_tips", {})
        for app_name in app_tips:
            if app_name.lower() in goal_lc:
                goal_apps.append(app_name)

        for app_name in goal_apps:
            tips = app_tips.get(app_name, [])
            if tips:
                lines.append(f"\n📋 Tips for {app_name}:")
                for tip in tips[-5:]:
                    lines.append(f"   • {tip}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Layout drift correction
    # ------------------------------------------------------------------

    def get_coordinate_corrections(self, app: str) -> dict:
        """
        Get known coordinate corrections for an app.
        Returns dict of {element_text: {actual_x, actual_y}}.
        """
        corrections = self._data.get("layout_corrections", {})
        return corrections.get(app.lower(), {})

    def get_stats(self) -> dict:
        """Return summary stats about vision memory."""
        lessons = self._data.get("lessons", [])
        success_count = sum(1 for l in lessons if l.get("success"))
        return {
            "total_lessons": len(lessons),
            "successful": success_count,
            "failed": len(lessons) - success_count,
            "success_rate": f"{success_count/len(lessons)*100:.0f}%" if lessons else "N/A",
            "apps_learned": list(self._data.get("app_tips", {}).keys()),
        }
