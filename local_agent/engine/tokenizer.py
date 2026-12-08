from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Sequence

import regex as unicode_regex

DEFAULT_PRETOKENIZE_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _extract_regex_pattern(pre_tokenizer_cfg: dict | None) -> str:
    if not isinstance(pre_tokenizer_cfg, dict):
        return DEFAULT_PRETOKENIZE_PATTERN

    ptype = pre_tokenizer_cfg.get("type")
    if ptype == "Split":
        pattern = pre_tokenizer_cfg.get("pattern", {})
        if isinstance(pattern, dict) and "Regex" in pattern:
            return str(pattern["Regex"])
    if ptype == "Sequence":
        for child in pre_tokenizer_cfg.get("pretokenizers", []):
            found = _extract_regex_pattern(child)
            if found != DEFAULT_PRETOKENIZE_PATTERN:
                return found
    return DEFAULT_PRETOKENIZE_PATTERN


def _get_adjacent_pairs(symbols: tuple[str, ...]) -> set[tuple[str, str]]:
    return {(symbols[i], symbols[i + 1]) for i in range(len(symbols) - 1)}


class BPETokenizer:
    def __init__(
        self,
        vocab: dict[str, int],
        merges: Sequence[tuple[str, str]],
        special_tokens: dict[str, int] | None = None,
        added_tokens: dict[str, int] | None = None,
        pattern: str = DEFAULT_PRETOKENIZE_PATTERN,
    ) -> None:
        self.vocab: dict[str, int] = dict(vocab)
        self.special_tokens: dict[str, int] = dict(special_tokens or {})
        self.added_tokens: dict[str, int] = dict(added_tokens or {})
        self.added_tokens.update(self.special_tokens)

        for tok, tid in self.added_tokens.items():
            self.vocab[tok] = tid

        self.id_to_token: dict[int, str] = {tid: tok for tok, tid in self.vocab.items()}
        self.added_token_ids: set[int] = set(self.added_tokens.values())
        self.special_token_ids: set[int] = set(self.special_tokens.values())
        self.merge_ranks: dict[tuple[str, str], int] = {
            pair: rank for rank, pair in enumerate(merges)
        }

        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {ch: b for b, ch in self.byte_encoder.items()}

        self._pre_re = unicode_regex.compile(pattern)
        self._bpe_cache: dict[str, tuple[str, ...]] = {}

        if self.added_tokens:
            escaped = [re.escape(t) for t in sorted(self.added_tokens, key=len, reverse=True)]
            self._added_re: re.Pattern[str] | None = re.compile("(" + "|".join(escaped) + ")")
        else:
            self._added_re = None

    @classmethod
    def from_file(cls, path: str | Path) -> "BPETokenizer":
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)

        model_cfg = data["model"]
        vocab: dict[str, int] = {str(k): int(v) for k, v in model_cfg["vocab"].items()}

        merges: list[tuple[str, str]] = []
        for entry in model_cfg.get("merges", []):
            if isinstance(entry, str):
                parts = entry.split(" ")
                if len(parts) == 2:
                    merges.append((parts[0], parts[1]))
            elif isinstance(entry, list) and len(entry) == 2:
                merges.append((str(entry[0]), str(entry[1])))

        special_tokens: dict[str, int] = {}
        added_tokens: dict[str, int] = {}
        for item in data.get("added_tokens", []):
            content = str(item["content"])
            tid = int(item["id"])
            added_tokens[content] = tid
            if item.get("special", False):
                special_tokens[content] = tid

        pattern = _extract_regex_pattern(data.get("pre_tokenizer"))
        return cls(
            vocab=vocab,
            merges=merges,
            special_tokens=special_tokens,
            added_tokens=added_tokens,
            pattern=pattern,
        )

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def token_to_id(self, token: str) -> int | None:
        return self.vocab.get(token)

    def _bpe(self, piece: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(piece)
        if cached is not None:
            return cached

        symbols = tuple(piece)
        if len(symbols) <= 1:
            self._bpe_cache[piece] = symbols
            return symbols

        while True:
            pairs = _get_adjacent_pairs(symbols)
            best_pair = min(pairs, key=lambda p: self.merge_ranks.get(p, float("inf")))
            if best_pair not in self.merge_ranks:
                break

            first, second = best_pair
            merged: list[str] = []
            i = 0
            n = len(symbols)
            while i < n:
                if i < n - 1 and symbols[i] == first and symbols[i + 1] == second:
                    merged.append(first + second)
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = tuple(merged)
            if len(symbols) == 1:
                break

        if len(self._bpe_cache) < 100_000:
            self._bpe_cache[piece] = symbols
        return symbols

    def _encode_ordinary(self, text: str) -> list[int]:
        ids: list[int] = []
        for match in self._pre_re.finditer(text):
            raw_bytes = match.group(0).encode("utf-8")
            encoded_piece = "".join(self.byte_encoder[b] for b in raw_bytes)
            for bpe_tok in self._bpe(encoded_piece):
                tid = self.vocab.get(bpe_tok)
                if tid is not None:
                    ids.append(tid)
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        if not text:
            return []
        if not allow_special or self._added_re is None:
            return self._encode_ordinary(text)

        ids: list[int] = []
        for segment in self._added_re.split(text):
            if not segment:
                continue
            added_id = self.added_tokens.get(segment)
            if added_id is not None:
                ids.append(added_id)
            else:
                ids.extend(self._encode_ordinary(segment))
        return ids

    def token_bytes(self, token_id: int) -> bytes:
        tok = self.id_to_token.get(token_id, "")
        if not tok:
            return b""
        if token_id in self.added_token_ids:
            return tok.encode("utf-8")
        return bytes(self.byte_decoder[ch] for ch in tok if ch in self.byte_decoder)

    def decode(self, token_ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        chunks: list[bytes] = []
        for tid in token_ids:
            if skip_special_tokens and tid in self.special_token_ids:
                continue
            chunks.append(self.token_bytes(tid))
        return b"".join(chunks).decode("utf-8", errors="replace")

    def create_stream_decoder(self, skip_special_tokens: bool = True) -> "StreamDecoder":
        return StreamDecoder(self, skip_special_tokens=skip_special_tokens)


class StreamDecoder:
    def __init__(self, tokenizer: BPETokenizer, skip_special_tokens: bool = True) -> None:
        self.tokenizer = tokenizer
        self.skip_special_tokens = skip_special_tokens
        self._pending = bytearray()

    def push(self, token_id: int) -> str:
        if self.skip_special_tokens and token_id in self.tokenizer.special_token_ids:
            return ""
        self._pending.extend(self.tokenizer.token_bytes(token_id))
        if not self._pending:
            return ""

        try:
            text = self._pending.decode("utf-8")
            self._pending.clear()
            return text
        except UnicodeDecodeError as exc:
            if exc.reason == "unexpected end of data" and exc.start > 0:
                valid = bytes(self._pending[: exc.start]).decode("utf-8")
                del self._pending[: exc.start]
                return valid
            if exc.reason == "unexpected end of data":
                return ""
            text = self._pending.decode("utf-8", errors="replace")
            self._pending.clear()
            return text

    def flush(self) -> str:
        if not self._pending:
            return ""
        text = self._pending.decode("utf-8", errors="replace")
        self._pending.clear()
        return text
