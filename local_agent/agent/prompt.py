from __future__ import annotations

import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from local_agent.tools import ToolRegistry


@dataclass
class Message:
    role: str
    content: str


def _os_label() -> str:
    if sys.platform == "darwin":
        return f"macOS ({platform.machine()})"
    if sys.platform == "win32":
        return f"Windows ({platform.machine()})"
    return f"Linux ({platform.machine()})"


def build_system_prompt(registry: ToolRegistry, workspace_dir: Path) -> str:
    tool_specs = registry.format_prompt_specs()
    os_name = _os_label()
    return f"""You are Auralis, an expert local AI coding and problem-solving assistant running on {os_name}.
Workspace directory: {workspace_dir.resolve()}

Guidelines:
- For direct coding questions (e.g. "write a Python calculator"), write clean, complete, bug-free code directly in your reply.
- When asked to create or edit files, actually call `write_file` or `edit_file`, then verify your code with `run_python` or `run_shell`.
- Never run interactive `input()` or GUI loops inside `run_python`; test functions non-interactively with `assert` or `unittest`.
- For math, algorithms, or data problems, use `run_python` (prefer Python stdlib) to verify exact answers.
- For questions about local notes/codebase, use `search_documents` or `grep_files` and cite file paths and line numbers.
- Never fabricate tool outputs or show tool JSON as prose.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tool_specs}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>"""


def format_chatml(messages: Sequence[Message], add_generation_prompt: bool = True) -> str:
    parts: list[str] = []
    for msg in messages:
        if msg.role == "tool":
            parts.append(
                f"<|im_start|>user\n<tool_response>\n{msg.content}\n</tool_response><|im_end|>\n"
            )
        else:
            parts.append(f"<|im_start|>{msg.role}\n{msg.content}<|im_end|>\n")

    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)
