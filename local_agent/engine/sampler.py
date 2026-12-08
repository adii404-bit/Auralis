from __future__ import annotations

import time
from typing import Iterator, Sequence

import mlx.core as mx

from .model import KVCache, Transformer
from .types import GenerationStats, SamplerConfig


def apply_repetition_penalty(
    logits: mx.array,
    recent_tokens: Sequence[int],
    penalty: float,
) -> mx.array:
    if penalty == 1.0 or not recent_tokens:
        return logits
    unique_ids = sorted(set(recent_tokens))
    idx = mx.array(unique_ids, dtype=mx.int32)
    selected = logits[idx]
    penalized = mx.where(selected < 0, selected * penalty, selected / penalty)
    logits_list = logits.astype(mx.float32)
    logits_list = mx.array(logits_list)
    logits_list[idx] = penalized.astype(mx.float32)
    return logits_list


def sample_next_token(
    logits: mx.array,
    config: SamplerConfig,
    recent_tokens: Sequence[int] = (),
) -> int:
    logits = logits.astype(mx.float32)

    if config.repetition_penalty != 1.0 and recent_tokens:
        window = recent_tokens[-config.repetition_window :]
        logits = apply_repetition_penalty(logits, window, config.repetition_penalty)

    if config.temperature <= 0.0:
        token = mx.argmax(logits, axis=-1)
        mx.eval(token)
        return int(token.item())

    scaled = logits / config.temperature
    probs = mx.softmax(scaled, axis=-1)

    if config.min_p > 0.0:
        max_prob = mx.max(probs)
        threshold = max_prob * config.min_p
        probs = mx.where(probs >= threshold, probs, mx.zeros_like(probs))

    if 0 < config.top_k < probs.shape[-1]:
        sorted_indices = mx.argsort(probs)[::-1]
        sorted_probs = probs[sorted_indices]
        top_k_indices = sorted_indices[: config.top_k]
        top_k_probs = sorted_probs[: config.top_k]
    else:
        sorted_indices = mx.argsort(probs)[::-1]
        top_k_indices = sorted_indices
        top_k_probs = probs[sorted_indices]

    if 0.0 < config.top_p < 1.0:
        cum_probs = mx.cumsum(top_k_probs, axis=-1)
        keep = (cum_probs - top_k_probs) < config.top_p
        keep_first = mx.arange(top_k_probs.shape[0]) == 0
        top_k_probs = mx.where(keep | keep_first, top_k_probs, mx.zeros_like(top_k_probs))

    total = mx.sum(top_k_probs)
    if float(total.item()) <= 0.0:
        token = mx.argmax(logits, axis=-1)
        mx.eval(token)
        return int(token.item())

    norm_probs = top_k_probs / total
    log_probs = mx.log(mx.maximum(norm_probs, mx.array(1e-30, dtype=mx.float32)))
    sampled_pos = mx.random.categorical(log_probs)
    token = top_k_indices[sampled_pos]
    mx.eval(token)
    return int(token.item())


def generate_stream(
    model: Transformer,
    prompt_tokens: Sequence[int],
    config: SamplerConfig | None = None,
    cache: list[KVCache] | None = None,
    stats_out: GenerationStats | None = None,
) -> Iterator[int]:
    cfg = config or SamplerConfig()
    stats = stats_out if stats_out is not None else GenerationStats()
    stop_ids = set(model.config.eos_token_ids) | set(cfg.stop_token_ids)

    if cache is None:
        cache = model.create_cache()

    prompt_list = list(prompt_tokens)
    stats.prompt_tokens = len(prompt_list)
    stats.cached_prefix_tokens = cache[0].offset if cache else 0

    t0 = time.perf_counter()
    chunk_size = max(1, cfg.prefill_chunk_size)
    logits = None
    for start in range(0, len(prompt_list), chunk_size):
        chunk = prompt_list[start : start + chunk_size]
        is_last_chunk = (start + chunk_size) >= len(prompt_list)
        ids = mx.array([chunk], dtype=mx.int32)
        if is_last_chunk:
            logits = model(ids, cache=cache, last_token_only=True)
            mx.eval(logits, *[c.keys for c in cache if c.keys is not None])
        else:
            _ = model.forward_hidden(ids, cache=cache)
            mx.eval(*[c.keys for c in cache if c.keys is not None])

    stats.prefill_seconds = time.perf_counter() - t0
    if logits is None:
        stats.stop_reason = "empty_prompt"
        return

    generated: list[int] = []
    decode_start = time.perf_counter()

    try:
        next_token = sample_next_token(logits[0, -1, :], cfg, recent_tokens=generated)

        for step in range(cfg.max_tokens):
            if next_token in stop_ids:
                stats.stop_reason = "eos"
                break

            generated.append(next_token)
            stats.generated_tokens = len(generated)
            yield next_token

            if step + 1 >= cfg.max_tokens:
                stats.stop_reason = "max_tokens"
                break

            next_ids = mx.array([[next_token]], dtype=mx.int32)
            logits = model(next_ids, cache=cache, last_token_only=True)
            next_token = sample_next_token(logits[0, -1, :], cfg, recent_tokens=generated)
    finally:
        stats.decode_seconds = time.perf_counter() - decode_start
        stats.history_tokens = generated
        if hasattr(mx, "get_peak_memory"):
            try:
                stats.peak_memory_gb = mx.get_peak_memory() / (1024**3)
            except Exception:
                stats.peak_memory_gb = 0.0
