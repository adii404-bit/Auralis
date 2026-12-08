from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Collection

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.DOTALL)
_JSON_FENCE_BLOCK_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL)
_NON_JSON_FENCE_RE = re.compile(r"```(?!json\b)[A-Za-z0-9_+-]+", re.IGNORECASE)


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    parse_error: str | None = None


def _escape_control_chars_in_strings(raw: str) -> str:
    out: list[str] = []
    in_str = False
    escaped = False
    for ch in raw:
        if in_str:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                out.append(ch)
                escaped = True
            elif ch == '"':
                out.append(ch)
                in_str = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_str = True
            out.append(ch)
    return "".join(out)


def _repair_missing_key_quotes(raw: str) -> str:
    return re.sub(r'([{\s,])"([A-Za-z_][A-Za-z0-9_]*)\s*:\s*"', r'\1"\2": "', raw)


def _try_parse_json_obj(raw: str) -> dict[str, Any] | None:
    cleaned = _CODE_FENCE_RE.sub("", raw.strip())
    no_trailing = re.sub(r",\s*([}\]])", r"\1", cleaned)
    repaired = _repair_missing_key_quotes(no_trailing)
    escaped = _escape_control_chars_in_strings(repaired)

    for candidate in (cleaned, no_trailing, repaired, escaped):
        for strict in (True, False):
            try:
                obj = json.loads(candidate, strict=strict)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue

    name_m = re.search(r'"name"\s*:\s*"([A-Za-z_][A-Za-z0-9_]*)"', cleaned)
    if name_m:
        tool_name = name_m.group(1)
        if tool_name == "run_python":
            code_m = re.search(r'"code"?\s*:\s*"(.*)"\s*\}\s*\}?\s*$', cleaned, re.DOTALL)
            if code_m:
                code_str = code_m.group(1).replace('\\n', '\n').replace('\\t', '\t').replace('\\"', '"')
                return {"name": "run_python", "arguments": {"code": code_str}}
        elif tool_name == "write_file":
            path_m = re.search(r'"path"?\s*:\s*"([^"]+)"', cleaned)
            content_m = re.search(r'"content"?\s*:\s*"(.*)"\s*\}\s*\}?\s*$', cleaned, re.DOTALL)
            if path_m and content_m:
                content_str = (
                    content_m.group(1).replace('\\n', '\n').replace('\\t', '\t').replace('\\"', '"')
                )
                return {
                    "name": "write_file",
                    "arguments": {"path": path_m.group(1), "content": content_str},
                }

    return None


def _coerce_tool_call(obj: dict[str, Any]) -> ToolCall | None:
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    args = obj.get("arguments", {})
    if isinstance(args, str):
        parsed_args = _try_parse_json_obj(args)
        args = parsed_args if parsed_args is not None else {}
    if not isinstance(args, dict):
        args = {}
    return ToolCall(name=name.strip(), arguments=args)


def parse_model_output(
    raw_text: str,
    known_tools: Collection[str] | None = None,
) -> ParsedResponse:
    tool_calls: list[ToolCall] = []
    parse_error: str | None = None

    matches = list(_TOOL_CALL_RE.finditer(raw_text))
    if matches:
        for m in matches:
            obj = _try_parse_json_obj(m.group(1))
            if obj is None:
                parse_error = f"Malformed JSON inside <tool_call>: {m.group(1)[:200]}"
                continue
            tc = _coerce_tool_call(obj)
            if tc is None:
                parse_error = f"Missing 'name' in <tool_call>: {m.group(1)[:200]}"
                continue
            tool_calls.append(tc)

        visible_text = _TOOL_CALL_RE.sub("", raw_text).strip()
        return ParsedResponse(text=visible_text, tool_calls=tool_calls, parse_error=parse_error)

    if "<tool_call>" in raw_text:
        before, after = raw_text.split("<tool_call>", 1)
        obj = _try_parse_json_obj(after)
        if obj is not None:
            tc = _coerce_tool_call(obj)
            if tc is not None:
                return ParsedResponse(text=before.strip(), tool_calls=[tc])
        return ParsedResponse(
            text=before.strip(),
            tool_calls=[],
            parse_error="Unclosed or malformed <tool_call> block.",
        )

    if known_tools and not _NON_JSON_FENCE_RE.search(raw_text):
        known_set = set(known_tools)
        fence_calls: list[ToolCall] = []
        for fm in _JSON_FENCE_BLOCK_RE.finditer(raw_text):
            block = fm.group(1).strip()
            if not block.startswith("{"):
                continue
            obj = _try_parse_json_obj(block)
            if obj and obj.get("name") in known_set and "arguments" in obj:
                tc = _coerce_tool_call(obj)
                if tc is not None:
                    fence_calls.append(tc)
        if fence_calls:
            visible = _JSON_FENCE_BLOCK_RE.sub("", raw_text).strip()
            return ParsedResponse(text=visible, tool_calls=fence_calls)

        stripped = raw_text.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            obj = _try_parse_json_obj(stripped)
            if obj and obj.get("name") in known_set and "arguments" in obj:
                tc = _coerce_tool_call(obj)
                if tc is not None:
                    return ParsedResponse(text="", tool_calls=[tc])

    return ParsedResponse(text=raw_text.strip(), tool_calls=[])
