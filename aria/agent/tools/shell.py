"""
aria/agent/tools/shell.py
Shell command execution tool with comprehensive safety guards.
Ported from PicoClaw's pkg/tools/shell.go (MIT License).
"""
from __future__ import annotations

import logging
import os
import platform
import re
import subprocess
from pathlib import Path
from typing import Any

from .base import Tool, ToolResult

logger = logging.getLogger("aria.agent.tools.shell")

# ---------------------------------------------------------------------------
# Safety: deny patterns (compiled once at import time)
# ---------------------------------------------------------------------------
_DENY_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\brm\s+-[rf]{1,2}\b",
        r"\bdel\s+/[fq]\b",
        r"\brmdir\s+/s\b",
        r"\b(format|mkfs|diskpart)\b\s",
        r"\bdd\s+if=",
        r">\s*/dev/sd[a-z]\b",
        r"\b(shutdown|reboot|poweroff)\b",
        r":\(\)\s*\{.*\};\s*:",          # fork bomb
        r"\|\s*sh\b",
        r"\|\s*bash\b",
        r";\s*rm\s+-[rf]",
        r"&&\s*rm\s+-[rf]",
        r"\|\|\s*rm\s+-[rf]",
        r"<<\s*EOF",
        r"\$\(\s*curl\s+",
        r"\$\(\s*wget\s+",
        r"\bsudo\b",
        r"\bchown\b",
        r"\bpkill\b",
        r"\bkillall\b",
        r"\bkill\s+-9\b",
        r"\bcurl\b.*\|\s*(sh|bash)",
        r"\bwget\b.*\|\s*(sh|bash)",
        r"\bapt\s+(install|remove|purge)\b",
        r"\byum\s+(install|remove)\b",
        r"\bdnf\s+(install|remove)\b",
        r"\bdocker\s+run\b",
        r"\bdocker\s+exec\b",
        r"\bgit\s+push\b",
        r"\bssh\b.*@",
        r"\beval\b",
    ]
]


class ExecTool(Tool):
    """Execute a shell command and return its output.

    On Windows, commands run inside PowerShell.
    On Linux/macOS, commands run inside sh.

    Safety guards are applied before execution and cannot be bypassed.
    """

    DEFAULT_TIMEOUT = 60  # seconds

    def __init__(
        self,
        workspace: str = "",
        restrict_to_workspace: bool = True,
        timeout: int = DEFAULT_TIMEOUT,
        extra_deny_patterns: list[str] | None = None,
    ) -> None:
        self.workspace = workspace
        self.restrict_to_workspace = restrict_to_workspace
        self.timeout = timeout
        self._deny_patterns = list(_DENY_PATTERNS)
        if extra_deny_patterns:
            for p in extra_deny_patterns:
                self._deny_patterns.append(re.compile(p, re.IGNORECASE))

    @property
    def name(self) -> str:
        return "exec"

    @property
    def description(self) -> str:
        return (
            "Execute a shell command and return its output. "
            "Use for file operations, running scripts, checking system info, etc. "
            "Dangerous commands are blocked automatically."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute",
                },
                "working_dir": {
                    "type": "string",
                    "description": "Optional working directory (must be within workspace if restrictions are on)",
                },
            },
            "required": ["command"],
        }

    def execute(self, args: dict[str, Any]) -> ToolResult:
        command = str(args.get("command", "")).strip()
        if not command:
            return ToolResult.error("command is required")

        # Determine working directory
        cwd = self.workspace or os.getcwd()
        if "working_dir" in args and args["working_dir"]:
            requested_cwd = str(args["working_dir"])
            if self.restrict_to_workspace and self.workspace:
                try:
                    workspace_abs = Path(self.workspace).resolve()
                    req_abs = (workspace_abs / requested_cwd).resolve()
                    req_abs.relative_to(workspace_abs)  # raises ValueError if outside
                    cwd = str(req_abs)
                except ValueError:
                    return ToolResult.error(
                        f"working_dir '{requested_cwd}' is outside the workspace"
                    )
            else:
                cwd = requested_cwd

        # Run safety check
        guard_err = self._guard(command, cwd)
        if guard_err:
            logger.warning("SafetyGuard blocked: %s | %s", command, guard_err)
            return ToolResult.error(f"Command blocked by safety guard: {guard_err}")

        # Execute
        try:
            if platform.system() == "Windows":
                cmd_args = ["powershell", "-NoProfile", "-NonInteractive", "-Command", command]
            else:
                cmd_args = ["sh", "-c", command]

            logger.info("Executing: %s (cwd=%s)", command[:80], cwd)
            proc = subprocess.run(
                cmd_args,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                encoding="utf-8",
                errors="replace",
            )

            output = proc.stdout
            if proc.stderr:
                output += f"\nSTDERR:\n{proc.stderr}"
            if proc.returncode != 0:
                output += f"\nExit code: {proc.returncode}"
            if not output.strip():
                output = "(no output)"

            # Truncate to 10 KB
            if len(output) > 10_000:
                output = output[:10_000] + f"\n... (truncated, {len(output) - 10_000} more chars)"

            is_error = proc.returncode != 0
            return ToolResult(for_llm=output, for_user=output, is_error=is_error)

        except subprocess.TimeoutExpired:
            msg = f"Command timed out after {self.timeout}s"
            return ToolResult(for_llm=msg, for_user=msg, is_error=True)
        except Exception as exc:  # noqa: BLE001
            return ToolResult.error(f"Failed to execute command: {exc}")

    def _guard(self, command: str, cwd: str) -> str:
        """Return an error string if the command should be blocked, else return ''."""
        lower = command.lower()
        for pattern in self._deny_patterns:
            if pattern.search(lower):
                return f"dangerous pattern detected: {pattern.pattern}"

        if self.restrict_to_workspace and self.workspace:
            if "..\\" in command or "../" in command:
                return "path traversal detected"

            workspace_abs = str(Path(self.workspace).resolve())
            # Check any absolute paths in the command
            path_pattern = re.compile(r"[A-Za-z]:[\\\/][^\s\"\']+|\/[^\s\"\']+")
            for raw_path in path_pattern.findall(command):
                try:
                    abs_p = str(Path(raw_path).resolve())
                    Path(abs_p).relative_to(workspace_abs)
                except ValueError:
                    return f"path outside workspace: {raw_path}"
                except Exception:
                    pass  # Can't resolve → skip
        return ""
