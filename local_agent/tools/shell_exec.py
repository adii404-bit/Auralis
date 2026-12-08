from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

from .registry import Tool, ToolRegistry

_BLOCKED_PATTERNS = [
    re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f?\s+/(?:\s|$)"),
    re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
    re.compile(r"\bmkfs\b"),
    re.compile(r"\bdd\s+if="),
    re.compile(r"\b(?:rd|rmdir)\s+.*(/s|/q).*[a-zA-Z]:\\", re.IGNORECASE),
    re.compile(r"\bdel\s+.*(/s|/f|/q).*[a-zA-Z]:\\", re.IGNORECASE),
    re.compile(r"\bformat\s+[a-zA-Z]:", re.IGNORECASE),
    re.compile(r"\bRemove-Item\b.*-Recurse.*-Force.*[a-zA-Z]:\\", re.IGNORECASE),
]


def _shell_label() -> str:
    if sys.platform == "win32":
        return "Windows shell (cmd/PowerShell)"
    if sys.platform == "darwin":
        return "macOS shell (zsh/sh)"
    return "Linux shell (bash/sh)"


def register_shell_tool(
    registry: ToolRegistry,
    workspace_dir: Path,
    requires_approval: bool = True,
) -> None:
    def run_shell(command: str, timeout: int = 30) -> str:
        for pat in _BLOCKED_PATTERNS:
            if pat.search(command):
                return f"Blocked potentially destructive command: {command}"

        timeout = max(1, min(int(timeout), 120))
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=str(workspace_dir),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            elapsed = time.perf_counter() - t0
            parts = [f"exit_code: {proc.returncode} ({elapsed:.2f}s)"]
            if proc.stdout.strip():
                parts.append(f"stdout:\n{proc.stdout.rstrip()}")
            if proc.stderr.strip():
                parts.append(f"stderr:\n{proc.stderr.rstrip()}")
            return "\n".join(parts)
        except subprocess.TimeoutExpired:
            return f"Error: Command timed out after {timeout}s."

    registry.register(
        Tool(
            name="run_shell",
            description=(
                f"Run a {_shell_label()} command inside the workspace to run tests, "
                "compile code, inspect git status, or check system resources."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "timeout": {
                        "type": "integer",
                        "description": "Timeout in seconds (default 30, max 120).",
                    },
                },
                "required": ["command"],
            },
            handler=run_shell,
            requires_approval=requires_approval,
        )
    )
