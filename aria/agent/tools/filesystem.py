"""
aria/agent/tools/filesystem.py
File-system tools sandboxed to the agent workspace.
Ported from PicoClaw's pkg/tools/filesystem.go (MIT License).
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

from .base import Tool, ToolResult

logger = logging.getLogger("aria.agent.tools.filesystem")


def _validate_path(path: str, workspace: str, restrict: bool) -> tuple[str, str | None]:
    """Return (abs_path, error_message).  error_message is None on success."""
    if not workspace:
        return "", "workspace is not defined"
    workspace_abs = Path(workspace).resolve()
    p = Path(path)
    if p.is_absolute():
        abs_path = p.resolve()
    else:
        abs_path = (workspace_abs / path).resolve()
    if restrict:
        try:
            abs_path.relative_to(workspace_abs)
        except ValueError:
            return "", f"Access denied: path '{path}' is outside the workspace"
    return str(abs_path), None


class ReadFileTool(Tool):
    """Read the contents of a file."""

    def __init__(self, workspace: str = "", restrict: bool = True) -> None:
        self.workspace = workspace
        self.restrict = restrict

    @property
    def name(self) -> str:
        return "read_file"

    @property
    def description(self) -> str:
        return "Read the contents of a file and return its text."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to read"},
            },
            "required": ["path"],
        }

    def execute(self, args: dict[str, Any]) -> ToolResult:
        path = str(args.get("path", ""))
        if not path:
            return ToolResult.error("path is required")
        abs_path, err = _validate_path(path, self.workspace, self.restrict)
        if err:
            return ToolResult.error(err)
        try:
            content = Path(abs_path).read_text(encoding="utf-8", errors="replace")
            return ToolResult.ok(content)
        except FileNotFoundError:
            return ToolResult.error(f"File not found: {path}")
        except PermissionError:
            return ToolResult.error(f"Permission denied: {path}")
        except Exception as exc:  # noqa: BLE001
            return ToolResult.error(f"Failed to read file: {exc}")


class WriteFileTool(Tool):
    """Write content to a file (atomic write)."""

    def __init__(self, workspace: str = "", restrict: bool = True) -> None:
        self.workspace = workspace
        self.restrict = restrict

    @property
    def name(self) -> str:
        return "write_file"

    @property
    def description(self) -> str:
        return "Write content to a file. Creates parent directories if needed."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to write to"},
                "content": {"type": "string", "description": "Text content to write"},
            },
            "required": ["path", "content"],
        }

    def execute(self, args: dict[str, Any]) -> ToolResult:
        path = str(args.get("path", ""))
        content = str(args.get("content", ""))
        if not path:
            return ToolResult.error("path is required")
        abs_path, err = _validate_path(path, self.workspace, self.restrict)
        if err:
            return ToolResult.error(err)
        try:
            p = Path(abs_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            # Atomic write: write to temp, then rename
            tmp_path = p.parent / f"{p.name}.{int(time.time_ns())}.tmp"
            tmp_path.write_text(content, encoding="utf-8")
            tmp_path.replace(p)
            return ToolResult.silent_ok(f"File written: {abs_path} ({len(content)} chars)")
        except Exception as exc:  # noqa: BLE001
            return ToolResult.error(f"Failed to write file: {exc}")


class AppendFileTool(Tool):
    """Append content to a file."""

    def __init__(self, workspace: str = "", restrict: bool = True) -> None:
        self.workspace = workspace
        self.restrict = restrict

    @property
    def name(self) -> str:
        return "append_file"

    @property
    def description(self) -> str:
        return "Append content to the end of a file. Creates the file if it doesn't exist."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to append to"},
                "content": {"type": "string", "description": "Text content to append"},
            },
            "required": ["path", "content"],
        }

    def execute(self, args: dict[str, Any]) -> ToolResult:
        path = str(args.get("path", ""))
        content = str(args.get("content", ""))
        if not path:
            return ToolResult.error("path is required")
        abs_path, err = _validate_path(path, self.workspace, self.restrict)
        if err:
            return ToolResult.error(err)
        try:
            p = Path(abs_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a", encoding="utf-8") as f:
                f.write(content)
            return ToolResult.silent_ok(f"Appended to: {abs_path}")
        except Exception as exc:  # noqa: BLE001
            return ToolResult.error(f"Failed to append to file: {exc}")


class EditFileTool(Tool):
    """Replace a specific string in a file with new content."""

    def __init__(self, workspace: str = "", restrict: bool = True) -> None:
        self.workspace = workspace
        self.restrict = restrict

    @property
    def name(self) -> str:
        return "edit_file"

    @property
    def description(self) -> str:
        return (
            "Replace a specific string in a file with new content. "
            "Use this for targeted file edits without rewriting the whole file."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file"},
                "old_str": {"type": "string", "description": "String to find and replace"},
                "new_str": {"type": "string", "description": "Replacement string"},
            },
            "required": ["path", "old_str", "new_str"],
        }

    def execute(self, args: dict[str, Any]) -> ToolResult:
        path = str(args.get("path", ""))
        old_str = args.get("old_str", "")
        new_str = args.get("new_str", "")
        if not path:
            return ToolResult.error("path is required")
        abs_path, err = _validate_path(path, self.workspace, self.restrict)
        if err:
            return ToolResult.error(err)
        try:
            p = Path(abs_path)
            content = p.read_text(encoding="utf-8", errors="replace")
            if old_str not in content:
                return ToolResult.error(f"String not found in file: {old_str!r}")
            new_content = content.replace(old_str, new_str, 1)
            tmp_path = p.parent / f"{p.name}.{int(time.time_ns())}.tmp"
            tmp_path.write_text(new_content, encoding="utf-8")
            tmp_path.replace(p)
            return ToolResult.silent_ok(f"File edited: {abs_path}")
        except FileNotFoundError:
            return ToolResult.error(f"File not found: {path}")
        except Exception as exc:  # noqa: BLE001
            return ToolResult.error(f"Failed to edit file: {exc}")


class ListDirTool(Tool):
    """List files and directories in a path."""

    def __init__(self, workspace: str = "", restrict: bool = True) -> None:
        self.workspace = workspace
        self.restrict = restrict

    @property
    def name(self) -> str:
        return "list_dir"

    @property
    def description(self) -> str:
        return "List the files and subdirectories inside a directory."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory path to list (defaults to workspace root)",
                },
            },
            "required": [],
        }

    def execute(self, args: dict[str, Any]) -> ToolResult:
        path = str(args.get("path", ".")).strip() or "."
        abs_path, err = _validate_path(path, self.workspace, self.restrict)
        if err:
            return ToolResult.error(err)
        try:
            p = Path(abs_path)
            if not p.exists():
                return ToolResult.error(f"Path does not exist: {path}")
            if not p.is_dir():
                return ToolResult.error(f"Not a directory: {path}")
            entries = sorted(p.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
            lines = []
            for entry in entries:
                prefix = "DIR: " if entry.is_dir() else "FILE:"
                lines.append(f"{prefix} {entry.name}")
            return ToolResult.ok("\n".join(lines) if lines else "(empty directory)")
        except PermissionError:
            return ToolResult.error(f"Permission denied: {path}")
        except Exception as exc:  # noqa: BLE001
            return ToolResult.error(f"Failed to list directory: {exc}")


def filesystem_tools(workspace: str, restrict: bool = True) -> list[Tool]:
    """Convenience: return all filesystem tools configured for the given workspace."""
    return [
        ReadFileTool(workspace, restrict),
        WriteFileTool(workspace, restrict),
        AppendFileTool(workspace, restrict),
        EditFileTool(workspace, restrict),
        ListDirTool(workspace, restrict),
    ]
