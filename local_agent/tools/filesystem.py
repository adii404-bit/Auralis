from __future__ import annotations

import re
from pathlib import Path

from local_agent.rag.chunker import IGNORED_DIRS

from .registry import Tool, ToolRegistry


def _resolve_workspace_path(workspace_dir: Path, raw_path: str) -> Path:
    base = workspace_dir.resolve()
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(base)
    except ValueError as exc:
        raise PermissionError(
            f"Path '{raw_path}' escapes workspace '{base}'. Use paths inside the workspace."
        ) from exc
    return resolved


def register_filesystem_tools(
    registry: ToolRegistry,
    workspace_dir: Path,
    require_write_approval: bool = True,
) -> None:
    def list_files(path: str = ".", max_depth: int = 3) -> str:
        target = _resolve_workspace_path(workspace_dir, path)
        if not target.exists():
            return f"Error: Path does not exist: {path}"
        if target.is_file():
            return f"{target.relative_to(workspace_dir.resolve())} ({target.stat().st_size} bytes)"

        max_depth = max(1, min(int(max_depth), 6))
        base = workspace_dir.resolve()
        lines: list[str] = []

        def walk(cur: Path, depth: int) -> None:
            if depth > max_depth or len(lines) >= 200:
                return
            try:
                entries = sorted(cur.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except OSError:
                return
            for entry in entries:
                if entry.name in IGNORED_DIRS:
                    continue
                rel = entry.relative_to(base)
                indent = "  " * (depth - 1)
                if entry.is_dir():
                    lines.append(f"{indent}{rel}/")
                    walk(entry, depth + 1)
                else:
                    size = entry.stat().st_size
                    lines.append(f"{indent}{rel} ({size} B)")
                if len(lines) >= 200:
                    lines.append("... (listing truncated at 200 entries)")
                    return

        walk(target, 1)
        return "\n".join(lines) if lines else "(empty directory)"

    def read_file(path: str, start_line: int = 1, end_line: int = 200) -> str:
        target = _resolve_workspace_path(workspace_dir, path)
        if not target.is_file():
            return f"Error: File not found: {path}"
        text = target.read_text(encoding="utf-8", errors="replace")
        all_lines = text.splitlines()
        total = len(all_lines)
        start = max(1, int(start_line))
        end = min(total, max(start, int(end_line)))
        numbered = [f"{idx:4d} | {all_lines[idx - 1]}" for idx in range(start, end + 1)]
        header = f"File: {path} (lines {start}-{end} of {total})"
        return header + "\n" + "\n".join(numbered)

    def write_file(path: str, content: str) -> str:
        target = _resolve_workspace_path(workspace_dir, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        line_count = len(content.splitlines())
        return f"Wrote {len(content)} bytes ({line_count} lines) to {path}"

    def edit_file(path: str, old_text: str, new_text: str) -> str:
        target = _resolve_workspace_path(workspace_dir, path)
        if not target.is_file():
            return f"Error: File not found: {path}"
        original = target.read_text(encoding="utf-8")
        occurrences = original.count(old_text)
        if occurrences == 0:
            return f"Error: old_text not found in {path}. Read the file first to verify exact text."
        if occurrences > 1:
            return (
                f"Error: old_text appears {occurrences} times in {path}. "
                "Provide more surrounding context so the edit is unique."
            )
        updated = original.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        return f"Successfully updated {path}."

    def grep_files(pattern: str, path: str = ".") -> str:
        target = _resolve_workspace_path(workspace_dir, path)
        if not target.exists():
            return f"Error: Path not found: {path}"
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error:
            regex = re.compile(re.escape(pattern), re.IGNORECASE)

        base = workspace_dir.resolve()
        matches: list[str] = []
        files = [target] if target.is_file() else sorted(target.rglob("*"))

        for fp in files:
            if not fp.is_file():
                continue
            rel = fp.relative_to(base)
            if any(part in IGNORED_DIRS for part in rel.parts):
                continue
            try:
                if fp.stat().st_size > 1024 * 1024:
                    continue
                content = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for lineno, line in enumerate(content.splitlines(), start=1):
                if regex.search(line):
                    matches.append(f"{rel}:{lineno}: {line.strip()[:180]}")
                    if len(matches) >= 60:
                        matches.append("... (truncated at 60 matches)")
                        return "\n".join(matches)

        return "\n".join(matches) if matches else f"No matches for '{pattern}'."

    registry.register(
        Tool(
            name="list_files",
            description="List files and directories inside the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path (default '.')."},
                    "max_depth": {"type": "integer", "description": "Directory depth (default 3)."},
                },
            },
            handler=list_files,
            requires_approval=False,
        )
    )

    registry.register(
        Tool(
            name="read_file",
            description="Read lines from a file in the workspace with line numbers.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to file relative to workspace."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based end line (default 200)."},
                },
                "required": ["path"],
            },
            handler=read_file,
            requires_approval=False,
        )
    )

    registry.register(
        Tool(
            name="write_file",
            description="Create or overwrite a file in the workspace with full content.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Destination file path in workspace."},
                    "content": {"type": "string", "description": "Full text content to write."},
                },
                "required": ["path", "content"],
            },
            handler=write_file,
            requires_approval=require_write_approval,
        )
    )

    registry.register(
        Tool(
            name="edit_file",
            description="Replace a unique exact snippet inside an existing workspace file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to file in workspace."},
                    "old_text": {"type": "string", "description": "Exact existing text to replace."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
            },
            handler=edit_file,
            requires_approval=require_write_approval,
        )
    )

    registry.register(
        Tool(
            name="grep_files",
            description="Search workspace files for a regex or literal text pattern.",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or substring to search for."},
                    "path": {"type": "string", "description": "Subdirectory or file (default '.')."},
                },
                "required": ["pattern"],
            },
            handler=grep_files,
            requires_approval=False,
        )
    )
