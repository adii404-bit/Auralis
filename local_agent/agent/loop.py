from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any, Callable

from local_agent.engine import (
    BPETokenizer,
    GenerationStats,
    SamplerConfig,
    stream_generate,
)
from local_agent.tools import ToolRegistry, ToolResult

from .memory import ConversationMemory
from .parser import ToolCall, parse_model_output


@dataclass
class AgentConfig:
    max_steps: int = 10
    max_context_tokens: int = 12288
    sampler: SamplerConfig = None

    def __post_init__(self) -> None:
        if self.sampler is None:
            self.sampler = SamplerConfig()


@dataclass
class AgentCallbacks:
    on_text_chunk: Callable[[str], None] | None = None
    on_tool_call: Callable[[ToolCall], None] | None = None
    on_tool_result: Callable[[ToolResult], None] | None = None
    on_step_end: Callable[[int, GenerationStats], None] | None = None
    on_status: Callable[[str], None] | None = None


class LocalAgent:
    def __init__(
        self,
        model: Any,
        tokenizer: BPETokenizer,
        registry: ToolRegistry,
        system_prompt: str,
        config: AgentConfig | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.registry = registry
        self.config = config or AgentConfig()
        self.memory = ConversationMemory(
            system_prompt=system_prompt,
            tokenizer=tokenizer,
            max_context_tokens=self.config.max_context_tokens,
            reserve_output_tokens=self.config.sampler.max_tokens,
        )
        self.last_stats: GenerationStats | None = None

        im_end = tokenizer.token_to_id("<|im_end|>")
        endoftext = tokenizer.token_to_id("<|endoftext|>")
        extra_stops = [tid for tid in (im_end, endoftext) if tid is not None]
        self._stop_ids = tuple(set(self.config.sampler.stop_token_ids) | set(extra_stops))

    def embed_text(self, text: str) -> list[float]:
        ids = self.tokenizer.encode(text, allow_special=False)[:512]
        return self.model.embed(ids)

    def _generate_one_turn(
        self,
        callbacks: AgentCallbacks,
        stop_event: threading.Event | None = None,
    ) -> tuple[str, GenerationStats]:
        prompt_tokens = self.memory.build_prompt_tokens()
        sampler_cfg = SamplerConfig(
            max_tokens=self.config.sampler.max_tokens,
            temperature=self.config.sampler.temperature,
            top_p=self.config.sampler.top_p,
            top_k=self.config.sampler.top_k,
            min_p=self.config.sampler.min_p,
            repetition_penalty=self.config.sampler.repetition_penalty,
            repetition_window=self.config.sampler.repetition_window,
            prefill_chunk_size=self.config.sampler.prefill_chunk_size,
            stop_token_ids=self._stop_ids,
        )

        stats = GenerationStats()
        stream_decoder = self.tokenizer.create_stream_decoder(skip_special_tokens=True)

        full_text = ""
        in_tool_tag = False
        pending_buf = ""
        open_tag = "<tool_call>"
        close_tag = "</tool_call>"

        for token_id in stream_generate(
            self.model,
            prompt_tokens,
            config=sampler_cfg,
            cache=None,
            stats_out=stats,
        ):
            if stop_event is not None and stop_event.is_set():
                stats.stop_reason = "cancelled"
                break

            piece = stream_decoder.push(token_id)
            if not piece:
                continue
            full_text += piece

            if not in_tool_tag:
                pending_buf += piece
                if open_tag in pending_buf:
                    before, _ = pending_buf.split(open_tag, 1)
                    if before and callbacks.on_text_chunk:
                        callbacks.on_text_chunk(before)
                    pending_buf = ""
                    in_tool_tag = True
                else:
                    hold = 0
                    max_check = min(len(pending_buf), len(open_tag) - 1)
                    for k in range(max_check, 0, -1):
                        if open_tag.startswith(pending_buf[-k:]):
                            hold = k
                            break
                    emit = pending_buf[: len(pending_buf) - hold]
                    pending_buf = pending_buf[len(pending_buf) - hold :]
                    if emit and callbacks.on_text_chunk:
                        callbacks.on_text_chunk(emit)

            if close_tag in full_text:
                cutoff = full_text.rfind(close_tag) + len(close_tag)
                full_text = full_text[:cutoff]
                stats.stop_reason = "tool_call"
                break

            if "<tool_response>" in full_text:
                full_text = full_text.split("<tool_response>", 1)[0]
                stats.stop_reason = "tool_response_guard"
                break

        tail = stream_decoder.flush()
        if tail:
            full_text += tail
            if not in_tool_tag:
                pending_buf += tail

        if pending_buf and not in_tool_tag and callbacks.on_text_chunk:
            callbacks.on_text_chunk(pending_buf)

        self.last_stats = stats
        return full_text, stats

    def run(
        self,
        user_input: str,
        callbacks: AgentCallbacks | None = None,
        stop_event: threading.Event | None = None,
    ) -> str:
        cb = callbacks or AgentCallbacks()
        self.memory.add("user", user_input)

        known_tools = [t.name for t in self.registry.list_tools()]
        recent_signatures: list[str] = []
        final_answer = ""

        for step in range(1, self.config.max_steps + 1):
            if stop_event is not None and stop_event.is_set():
                break

            raw_output, stats = self._generate_one_turn(cb, stop_event=stop_event)
            if cb.on_step_end:
                cb.on_step_end(step, stats)

            if stop_event is not None and stop_event.is_set():
                if raw_output.strip():
                    self.memory.add("assistant", raw_output.strip())
                final_answer = parse_model_output(raw_output, known_tools=known_tools).text
                break

            parsed = parse_model_output(raw_output, known_tools=known_tools)
            self.memory.add("assistant", raw_output.strip())

            if parsed.parse_error and not parsed.tool_calls:
                self.memory.add(
                    "tool",
                    f"Tool call formatting error: {parsed.parse_error}\n"
                    'Please emit valid JSON inside <tool_call>{"name": "...", "arguments": {...}}</tool_call> '
                    "or provide your final answer directly.",
                )
                continue

            if not parsed.tool_calls:
                final_answer = parsed.text
                break

            for tc in parsed.tool_calls:
                if stop_event is not None and stop_event.is_set():
                    break
                sig = f"{tc.name}:{json.dumps(tc.arguments, sort_keys=True)}"
                if sig in recent_signatures[-4:]:
                    dup_msg = (
                        f"Loop guard: You already called '{tc.name}' with these exact arguments. "
                        "Do NOT repeat the same failing call—either inspect the file with read_file, "
                        "try a genuinely different fix, or give your final answer."
                    )
                    self.memory.add("tool", dup_msg)
                    continue
                recent_signatures.append(sig)

                if cb.on_tool_call:
                    cb.on_tool_call(tc)

                result = self.registry.execute(tc.name, tc.arguments)
                if cb.on_tool_result:
                    cb.on_tool_result(result)

                tool_payload = (
                    f"Tool: {result.tool_name}\n"
                    f"Status: {'ok' if result.ok else 'error'}\n"
                    f"Output:\n{result.output}"
                )
                self.memory.add("tool", tool_payload)
        else:
            if cb.on_status:
                cb.on_status(f"Reached max agent steps ({self.config.max_steps}).")
            self.memory.add(
                "user",
                "You have reached the tool step limit. Summarize your findings and give the best final answer now without calling any more tools.",
            )
            raw_output, stats = self._generate_one_turn(cb, stop_event=stop_event)
            if cb.on_step_end:
                cb.on_step_end(self.config.max_steps + 1, stats)
            self.memory.add("assistant", raw_output.strip())
            final_answer = parse_model_output(raw_output).text

        return final_answer
