"""
aria/agent/heartbeat.py
Heartbeat / periodic task scheduler.
Ported from PicoClaw's heartbeat/cron logic (MIT License).

Reads aria/workspace/HEARTBEAT.md to determine what tasks to run on a schedule.
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from .loop import AgentLoop

logger = logging.getLogger("aria.agent.heartbeat")


class HeartbeatScheduler:
    """Runs periodic background tasks defined in HEARTBEAT.md.

    HEARTBEAT.md format::

        # Heartbeat Tasks

        ## Every 30 minutes
        Check the news and summarize anything important in tech.

        ## Every 1 hour
        Check my calendar for upcoming events.

        ## Daily at 09:00
        Give a morning briefing.

    Each section header is parsed for a schedule interval.
    The body text is sent to the AgentLoop as a heartbeat message.
    """

    def __init__(self, workspace: str, agent_loop: "AgentLoop") -> None:
        self._workspace = Path(workspace)
        self._agent = agent_loop
        self._tasks: list[_HeartbeatTask] = []
        self._running = False
        self._thread: threading.Thread | None = None

    def load(self) -> None:
        """Parse HEARTBEAT.md and register tasks."""
        hb_path = self._workspace / "HEARTBEAT.md"
        if not hb_path.exists():
            logger.debug("No HEARTBEAT.md found at %s", hb_path)
            return
        try:
            content = hb_path.read_text(encoding="utf-8")
            self._tasks = _parse_heartbeat(content)
            logger.info("Loaded %d heartbeat task(s)", len(self._tasks))
        except Exception as exc:
            logger.error("Failed to load HEARTBEAT.md: %s", exc)

    def start(self) -> None:
        """Start the background scheduler thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._scheduler_loop,
            daemon=True,
            name="aria-heartbeat-scheduler",
        )
        self._thread.start()
        logger.info("Heartbeat scheduler started (%d tasks)", len(self._tasks))

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)

    def _scheduler_loop(self) -> None:
        while self._running:
            now = datetime.now()
            for task in self._tasks:
                if task.should_run(now):
                    task.last_run = now
                    self._run_task(task)
            time.sleep(10)  # check every 10 seconds

    def _run_task(self, task: "_HeartbeatTask") -> None:
        def _do() -> None:
            try:
                logger.info("Running heartbeat task: %s", task.label[:60])
                result = self._agent.run_heartbeat(task.content)
                logger.debug("Heartbeat result: %s", result[:120])
            except Exception as exc:
                logger.error("Heartbeat task failed (%s): %s", task.label, exc)

        t = threading.Thread(target=_do, daemon=True, name=f"heartbeat-{task.label[:20]}")
        t.start()


class _HeartbeatTask:
    def __init__(self, label: str, content: str, interval_seconds: int) -> None:
        self.label = label
        self.content = content
        self.interval = interval_seconds
        self.last_run: datetime | None = None

    def should_run(self, now: datetime) -> bool:
        if self.last_run is None:
            return True
        return (now - self.last_run).total_seconds() >= self.interval


def _parse_heartbeat(md: str) -> list["_HeartbeatTask"]:
    """Parse HEARTBEAT.md into a list of HeartbeatTasks."""
    import re

    tasks: list[_HeartbeatTask] = []
    sections = re.split(r"^##\s+", md, flags=re.MULTILINE)
    for section in sections:
        lines = section.strip().splitlines()
        if not lines:
            continue
        header = lines[0].strip()
        content = "\n".join(lines[1:]).strip()
        if not content or not header:
            continue
        interval = _parse_interval(header)
        if interval <= 0:
            logger.debug("Could not parse interval from: %r", header)
            continue
        tasks.append(_HeartbeatTask(label=header, content=content, interval_seconds=interval))
    return tasks


def _parse_interval(header: str) -> int:
    """Return interval in seconds from a header like 'Every 30 minutes' or 'Daily at 09:00'."""
    import re

    header_lower = header.lower()

    # "every X minutes/hours/seconds"
    m = re.search(r"every\s+(\d+)\s*(minute|hour|second|min|sec|hr)s?", header_lower)
    if m:
        n = int(m.group(1))
        unit = m.group(2)
        if unit.startswith("s"):
            return n
        elif unit.startswith("m"):
            return n * 60
        elif unit in ("h", "hr", "hour"):
            return n * 3600

    # "daily" / "every day" → 24 hours
    if "daily" in header_lower or "every day" in header_lower:
        return 86_400

    # "weekly" / "every week" → 7 days
    if "weekly" in header_lower or "every week" in header_lower:
        return 7 * 86_400

    # "hourly" → 1 hour
    if "hourly" in header_lower:
        return 3600

    return 0
