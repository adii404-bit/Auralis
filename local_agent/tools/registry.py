from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class ToolResult:
    tool_name: str
    ok: bool
    output: str
    denied: bool = False


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., str]
    requires_approval: bool = False


ApprovalCallback = Callable[[str, dict[str, Any]], bool]


class ToolRegistry:
    def __init__(
        self,
        approval_callback: ApprovalCallback | None = None,
        max_output_chars: int = 8000,
    ) -> None:
        self._tools: dict[str, Tool] = {}
        self.approval_callback = approval_callback
        self.auto_approve: bool = False
        self.max_output_chars = max_output_chars

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def format_prompt_specs(self) -> str:
        lines = []
        for t in self._tools.values():
            spec = {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            lines.append(json.dumps(spec))
        return "\n".join(lines)

    def execute(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            available = ", ".join(self._tools.keys())
            return ToolResult(
                tool_name=name,
                ok=False,
                output=f"Error: Unknown tool '{name}'. Available tools: {available}",
            )

        if tool.requires_approval and not self.auto_approve and self.approval_callback is not None:
            approved = self.approval_callback(name, arguments)
            if not approved:
                return ToolResult(
                    tool_name=name,
                    ok=False,
                    denied=True,
                    output=f"User denied permission to run tool '{name}'. Explain or ask how to proceed.",
                )

        try:
            raw_output = tool.handler(**arguments)
            text = str(raw_output)
            if len(text) > self.max_output_chars:
                half = self.max_output_chars // 2
                omitted = len(text) - self.max_output_chars
                text = (
                    text[:half]
                    + f"\n\n... [{omitted} characters truncated] ...\n\n"
                    + text[-half:]
                )
            is_ok = True
            if text.startswith(("Error:", "Blocked ")):
                is_ok = False
            elif text.startswith("exit_code: ") and not text.startswith("exit_code: 0"):
                is_ok = False
            return ToolResult(tool_name=name, ok=is_ok, output=text)
        except TypeError as exc:
            return ToolResult(
                tool_name=name,
                ok=False,
                output=f"Argument error calling '{name}': {exc}",
            )
        except Exception as exc:
            return ToolResult(
                tool_name=name,
                ok=False,
                output=f"Tool '{name}' failed with {type(exc).__name__}: {exc}",
            )
