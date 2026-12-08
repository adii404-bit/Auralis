from __future__ import annotations

from local_agent.engine.tokenizer import BPETokenizer

from .prompt import Message, format_chatml


class ConversationMemory:
    def __init__(
        self,
        system_prompt: str,
        tokenizer: BPETokenizer,
        max_context_tokens: int = 12288,
        reserve_output_tokens: int = 1536,
    ) -> None:
        self.system_prompt = system_prompt
        self.tokenizer = tokenizer
        self.max_context_tokens = max_context_tokens
        self.reserve_output_tokens = reserve_output_tokens
        self.messages: list[Message] = []

    def add(self, role: str, content: str) -> None:
        self.messages.append(Message(role=role, content=content))

    def clear(self) -> None:
        self.messages.clear()

    def update_system_prompt(self, new_prompt: str) -> None:
        self.system_prompt = new_prompt

    def build_prompt_tokens(self) -> list[int]:
        budget = max(512, self.max_context_tokens - self.reserve_output_tokens)
        sys_msg = [Message(role="system", content=self.system_prompt)]

        window = list(self.messages)
        while len(window) > 1:
            prompt_str = format_chatml(sys_msg + window, add_generation_prompt=True)
            tokens = self.tokenizer.encode(prompt_str, allow_special=True)
            if len(tokens) <= budget:
                return tokens
            window.pop(0)

        prompt_str = format_chatml(sys_msg + window, add_generation_prompt=True)
        tokens = self.tokenizer.encode(prompt_str, allow_special=True)
        if len(tokens) > budget:
            sys_tokens = self.tokenizer.encode(
                format_chatml(sys_msg, add_generation_prompt=False), allow_special=True
            )
            tail_budget = max(256, budget - len(sys_tokens))
            return sys_tokens + tokens[-tail_budget:]
        return tokens
