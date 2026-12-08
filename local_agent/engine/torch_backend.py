from __future__ import annotations

import json
import math
import mmap
import struct
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
import torch.nn.functional as F

from .config import ModelConfig
from .types import GenerationStats, SamplerConfig


def select_torch_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_torch_memory_gb(device: torch.device) -> tuple[float, float]:
    if device.type == "cuda":
        active = torch.cuda.memory_allocated(device) / (1024**3)
        peak = torch.cuda.max_memory_allocated(device) / (1024**3)
        return active, peak
    if device.type == "mps" and hasattr(torch, "mps"):
        try:
            active = torch.mps.current_allocated_memory() / (1024**3)
            return active, active
        except Exception:
            return 0.0, 0.0
    return 0.0, 0.0


_SAFETENSORS_DTYPE_MAP = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
    "U32": torch.int32,
}


def load_safetensors_file_torch(
    path: str | Path,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], int, int]:
    file_path = Path(path)
    tensors: dict[str, torch.Tensor] = {}
    tensor_count = 0
    total_bytes = 0

    with file_path.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Invalid safetensors file (too short): {file_path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_offset = 8 + header_len

        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                dtype_str = info["dtype"]
                if dtype_str not in _SAFETENSORS_DTYPE_MAP:
                    raise ValueError(f"Unsupported safetensors dtype '{dtype_str}' for tensor '{name}'")
                torch_dtype = _SAFETENSORS_DTYPE_MAP[dtype_str]
                shape = tuple(int(d) for d in info["shape"])
                start, end = info["data_offsets"]
                nbytes = max(0, end - start)
                total_bytes += nbytes
                tensor_count += 1

                if nbytes == 0:
                    t = torch.empty(shape, dtype=torch_dtype)
                else:
                    raw = bytes(mm[data_offset + start : data_offset + end])
                    t = torch.frombuffer(bytearray(raw), dtype=torch_dtype).reshape(shape).clone()

                tensors[name] = t.to(device=device)

    return tensors, tensor_count, total_bytes


def load_model_weights_torch(
    model_dir: str | Path,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    base = Path(model_dir)
    index_path = base / "model.safetensors.index.json"
    if index_path.exists():
        with index_path.open("r", encoding="utf-8") as f:
            index_data = json.load(f)
        shard_files = [base / name for name in sorted(set(index_data["weight_map"].values()))]
    else:
        shard_files = sorted(base.glob("*.safetensors"))

    if not shard_files:
        raise FileNotFoundError(f"No .safetensors files found in {base}")

    weights: dict[str, torch.Tensor] = {}
    total_tensors = 0
    total_bytes = 0

    for shard in shard_files:
        shard_tensors, count, nbytes = load_safetensors_file_torch(shard, device=device)
        weights.update(shard_tensors)
        total_tensors += count
        total_bytes += nbytes

    summary = {
        "shards": len(shard_files),
        "tensors": total_tensors,
        "weight_gb": total_bytes / (1024**3),
    }
    return weights, summary


def unpack_affine_quantized(
    packed: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor | None,
    bits: int,
    group_size: int,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    pack_factor = 32 // bits
    mask = (1 << bits) - 1
    shifts = torch.arange(0, 32, bits, device=packed.device, dtype=torch.int32)
    unsigned = packed.to(torch.int64) & 0xFFFFFFFF
    unpacked = ((unsigned.unsqueeze(-1) >> shifts) & mask).reshape(*packed.shape[:-1], packed.shape[-1] * pack_factor)

    out_dim, in_dim = unpacked.shape
    grouped = unpacked.reshape(out_dim, in_dim // group_size, group_size).to(target_dtype)
    s = scales.to(target_dtype).unsqueeze(-1)
    if biases is not None:
        b = biases.to(target_dtype).unsqueeze(-1)
        deq = grouped * s + b
    else:
        deq = grouped * s
    return deq.reshape(out_dim, in_dim)


def torch_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f32 = x.float()
    inv_rms = torch.rsqrt(torch.mean(x_f32 * x_f32, dim=-1, keepdim=True) + eps)
    return (x_f32 * inv_rms).to(x.dtype) * weight


def torch_apply_rope(
    x: torch.Tensor,
    offset: int,
    head_dim: int,
    theta: float,
) -> torch.Tensor:
    seq_len = x.shape[2]
    half = head_dim // 2
    idx = torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (idx / float(head_dim)))
    positions = torch.arange(offset, offset + seq_len, device=x.device, dtype=torch.float32)
    angles = positions[:, None] * inv_freq[None, :]
    cos = torch.cos(angles)[None, None, :, :]
    sin = torch.sin(angles)[None, None, :, :]

    x_f32 = x.float()
    x1 = x_f32[..., :half]
    x2 = x_f32[..., half:]
    rotated = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return rotated.to(x.dtype)


class TorchLinearLayer:
    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        scales: torch.Tensor | None = None,
        biases: torch.Tensor | None = None,
        bits: int = 4,
        group_size: int = 64,
        compute_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.weight = weight
        self.bias = bias.to(compute_dtype) if bias is not None else None
        self.scales = scales
        self.biases = biases
        self.bits = bits
        self.group_size = group_size
        self.compute_dtype = compute_dtype
        self.is_quantized = scales is not None
        if not self.is_quantized:
            self.weight = self.weight.to(compute_dtype)

    @classmethod
    def from_weights(
        cls,
        weights: dict[str, torch.Tensor],
        prefix: str,
        config: ModelConfig,
        compute_dtype: torch.dtype,
    ) -> "TorchLinearLayer":
        return cls(
            weight=weights[f"{prefix}.weight"],
            bias=weights.get(f"{prefix}.bias"),
            scales=weights.get(f"{prefix}.scales"),
            biases=weights.get(f"{prefix}.biases"),
            bits=config.quant_bits or 4,
            group_size=config.quant_group_size or 64,
            compute_dtype=compute_dtype,
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_quantized:
            w = unpack_affine_quantized(
                self.weight,
                self.scales,
                self.biases,
                bits=self.bits,
                group_size=self.group_size,
                target_dtype=x.dtype,
            )
        else:
            w = self.weight
        return F.linear(x, w, self.bias)


class TorchEmbeddingLayer:
    def __init__(
        self,
        weight: torch.Tensor,
        scales: torch.Tensor | None = None,
        biases: torch.Tensor | None = None,
        bits: int = 4,
        group_size: int = 64,
        compute_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.bits = bits
        self.group_size = group_size
        self.compute_dtype = compute_dtype
        self.is_quantized = scales is not None
        if not self.is_quantized:
            self.weight = self.weight.to(compute_dtype)

    @classmethod
    def from_weights(
        cls,
        weights: dict[str, torch.Tensor],
        prefix: str,
        config: ModelConfig,
        compute_dtype: torch.dtype,
    ) -> "TorchEmbeddingLayer":
        return cls(
            weight=weights[f"{prefix}.weight"],
            scales=weights.get(f"{prefix}.scales"),
            biases=weights.get(f"{prefix}.biases"),
            bits=config.quant_bits or 4,
            group_size=config.quant_group_size or 64,
            compute_dtype=compute_dtype,
        )

    def __call__(self, token_ids: torch.Tensor) -> torch.Tensor:
        if self.is_quantized:
            flat_ids = token_ids.reshape(-1)
            w_rows = self.weight[flat_ids]
            s_rows = self.scales[flat_ids]
            b_rows = self.biases[flat_ids] if self.biases is not None else None
            deq = unpack_affine_quantized(
                w_rows,
                s_rows,
                b_rows,
                bits=self.bits,
                group_size=self.group_size,
                target_dtype=self.compute_dtype,
            )
            return deq.reshape(*token_ids.shape, -1)
        return F.embedding(token_ids, self.weight)

    def as_linear(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_quantized:
            w = unpack_affine_quantized(
                self.weight,
                self.scales,
                self.biases,
                bits=self.bits,
                group_size=self.group_size,
                target_dtype=x.dtype,
            )
            return F.linear(x, w)
        return F.linear(x, self.weight)


class TorchKVCache:
    STEP = 256

    def __init__(self) -> None:
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self.offset: int = 0

    def update_and_fetch(
        self,
        new_keys: torch.Tensor,
        new_values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prev = self.offset
        seq_len = new_keys.shape[2]
        needed = prev + seq_len

        if self.keys is None or needed > self.keys.shape[2]:
            batch, kv_heads, _, head_dim = new_keys.shape
            n_steps = (needed + self.STEP - 1) // self.STEP
            new_cap = n_steps * self.STEP
            k_buf = torch.zeros(
                (batch, kv_heads, new_cap, head_dim),
                dtype=new_keys.dtype,
                device=new_keys.device,
            )
            v_buf = torch.zeros(
                (batch, kv_heads, new_cap, head_dim),
                dtype=new_values.dtype,
                device=new_values.device,
            )
            if self.keys is not None and prev > 0:
                k_buf[..., :prev, :] = self.keys[..., :prev, :]
                v_buf[..., :prev, :] = self.values[..., :prev, :]
            self.keys = k_buf
            self.values = v_buf

        self.keys[..., prev:needed, :] = new_keys
        self.values[..., prev:needed, :] = new_values
        self.offset = needed
        return self.keys[..., :needed, :], self.values[..., :needed, :]

    def trim(self, new_offset: int) -> None:
        self.offset = max(0, min(self.offset, new_offset))


def _torch_causal_mask(q_len: int, kv_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    q_pos = torch.arange(kv_len - q_len, kv_len, device=device)[:, None]
    k_pos = torch.arange(kv_len, device=device)[None, :]
    allowed = k_pos <= q_pos
    mask = torch.where(allowed, torch.tensor(0.0, device=device, dtype=dtype), torch.tensor(-1e9, device=device, dtype=dtype))
    return mask[None, None, :, :]


class TorchAttentionBlock:
    def __init__(
        self,
        config: ModelConfig,
        weights: dict[str, torch.Tensor],
        prefix: str,
        compute_dtype: torch.dtype,
    ) -> None:
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.rope_theta = config.rope_theta
        self.rms_norm_eps = config.rms_norm_eps

        self.q_proj = TorchLinearLayer.from_weights(weights, f"{prefix}.q_proj", config, compute_dtype)
        self.k_proj = TorchLinearLayer.from_weights(weights, f"{prefix}.k_proj", config, compute_dtype)
        self.v_proj = TorchLinearLayer.from_weights(weights, f"{prefix}.v_proj", config, compute_dtype)
        self.o_proj = TorchLinearLayer.from_weights(weights, f"{prefix}.o_proj", config, compute_dtype)

        qn = weights.get(f"{prefix}.q_norm.weight")
        kn = weights.get(f"{prefix}.k_norm.weight")
        self.q_norm_weight = qn.to(compute_dtype) if qn is not None else None
        self.k_norm_weight = kn.to(compute_dtype) if kn is not None else None

    def __call__(self, x: torch.Tensor, cache: TorchKVCache | None = None) -> torch.Tensor:
        batch, seq_len, _ = x.shape

        q = self.q_proj(x).reshape(batch, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(batch, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(batch, seq_len, self.num_kv_heads, self.head_dim)

        if self.q_norm_weight is not None:
            q = torch_rms_norm(q, self.q_norm_weight, self.rms_norm_eps)
        if self.k_norm_weight is not None:
            k = torch_rms_norm(k, self.k_norm_weight, self.rms_norm_eps)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        offset = cache.offset if cache is not None else 0
        q = torch_apply_rope(q, offset=offset, head_dim=self.head_dim, theta=self.rope_theta)
        k = torch_apply_rope(k, offset=offset, head_dim=self.head_dim, theta=self.rope_theta)

        if cache is not None:
            k, v = cache.update_and_fetch(k, v)

        if self.num_heads != self.num_kv_heads:
            repeats = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)

        kv_len = k.shape[2]
        if seq_len == 1:
            attn_out = F.scaled_dot_product_attention(q, k, v, scale=self.scale, is_causal=False)
        elif offset == 0:
            attn_out = F.scaled_dot_product_attention(q, k, v, scale=self.scale, is_causal=True)
        else:
            mask = _torch_causal_mask(seq_len, kv_len, q.device, q.dtype)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale)

        attn_out = attn_out.transpose(1, 2).contiguous().reshape(batch, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


class TorchSwiGLUMLP:
    def __init__(
        self,
        config: ModelConfig,
        weights: dict[str, torch.Tensor],
        prefix: str,
        compute_dtype: torch.dtype,
    ) -> None:
        self.gate_proj = TorchLinearLayer.from_weights(weights, f"{prefix}.gate_proj", config, compute_dtype)
        self.up_proj = TorchLinearLayer.from_weights(weights, f"{prefix}.up_proj", config, compute_dtype)
        self.down_proj = TorchLinearLayer.from_weights(weights, f"{prefix}.down_proj", config, compute_dtype)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TorchTransformerBlock:
    def __init__(
        self,
        config: ModelConfig,
        weights: dict[str, torch.Tensor],
        layer_idx: int,
        compute_dtype: torch.dtype,
    ) -> None:
        prefix = f"model.layers.{layer_idx}"
        self.eps = config.rms_norm_eps
        self.input_layernorm = weights[f"{prefix}.input_layernorm.weight"].to(compute_dtype)
        self.post_attention_layernorm = weights[f"{prefix}.post_attention_layernorm.weight"].to(compute_dtype)
        self.self_attn = TorchAttentionBlock(config, weights, f"{prefix}.self_attn", compute_dtype)
        self.mlp = TorchSwiGLUMLP(config, weights, f"{prefix}.mlp", compute_dtype)

    def __call__(self, x: torch.Tensor, cache: TorchKVCache | None = None) -> torch.Tensor:
        x = x + self.self_attn(torch_rms_norm(x, self.input_layernorm, self.eps), cache=cache)
        x = x + self.mlp(torch_rms_norm(x, self.post_attention_layernorm, self.eps))
        return x


class TorchTransformer:
    backend_name = "torch"

    def __init__(
        self,
        config: ModelConfig,
        weights: dict[str, torch.Tensor],
        device: torch.device | None = None,
    ) -> None:
        self.config = config
        self.device = device or select_torch_device()
        if self.device.type == "cuda":
            self.compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif self.device.type == "mps":
            self.compute_dtype = torch.float16
        else:
            self.compute_dtype = torch.bfloat16 if hasattr(torch, "bfloat16") else torch.float32

        self.embed_tokens = TorchEmbeddingLayer.from_weights(
            weights, "model.embed_tokens", config, self.compute_dtype
        )
        self.layers = [
            TorchTransformerBlock(config, weights, i, self.compute_dtype)
            for i in range(config.num_hidden_layers)
        ]
        self.norm_weight = weights["model.norm.weight"].to(self.compute_dtype)
        if "lm_head.weight" in weights:
            self.lm_head: TorchLinearLayer | None = TorchLinearLayer.from_weights(
                weights, "lm_head", config, self.compute_dtype
            )
        else:
            self.lm_head = None

    def create_cache(self) -> list[TorchKVCache]:
        return [TorchKVCache() for _ in range(self.config.num_hidden_layers)]

    @torch.inference_mode()
    def forward_hidden(
        self,
        token_ids: torch.Tensor,
        cache: list[TorchKVCache] | None = None,
    ) -> torch.Tensor:
        h = self.embed_tokens(token_ids)
        for i, layer in enumerate(self.layers):
            layer_cache = cache[i] if cache is not None else None
            h = layer(h, cache=layer_cache)
        return torch_rms_norm(h, self.norm_weight, self.config.rms_norm_eps)

    @torch.inference_mode()
    def __call__(
        self,
        token_ids: torch.Tensor,
        cache: list[TorchKVCache] | None = None,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        h = self.forward_hidden(token_ids, cache=cache)
        if last_token_only:
            h = h[:, -1:, :]
        if self.lm_head is not None:
            return self.lm_head(h)
        return self.embed_tokens.as_linear(h)

    @torch.inference_mode()
    def embed(self, token_ids: Sequence[int]) -> list[float]:
        if not token_ids:
            return [0.0] * self.config.hidden_size
        ids = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        h = self.forward_hidden(ids, cache=None)
        pooled = h[0].float().mean(dim=0)
        norm = torch.sqrt(torch.sum(pooled * pooled) + 1e-12)
        return (pooled / norm).cpu().tolist()


def _torch_sample_next_token(
    logits: torch.Tensor,
    config: SamplerConfig,
    recent_tokens: Sequence[int] = (),
) -> int:
    logits = logits.float().clone()

    if config.repetition_penalty != 1.0 and recent_tokens:
        window = sorted(set(recent_tokens[-config.repetition_window :]))
        idx = torch.tensor(window, dtype=torch.long, device=logits.device)
        selected = logits[idx]
        logits[idx] = torch.where(
            selected < 0,
            selected * config.repetition_penalty,
            selected / config.repetition_penalty,
        )

    if config.temperature <= 0.0:
        return int(torch.argmax(logits).item())

    probs = torch.softmax(logits / config.temperature, dim=-1)

    if config.min_p > 0.0:
        threshold = probs.max() * config.min_p
        probs = torch.where(probs >= threshold, probs, torch.zeros_like(probs))

    if 0 < config.top_k < probs.shape[-1]:
        top_probs, top_indices = torch.topk(probs, k=config.top_k, sorted=True)
    else:
        top_probs, top_indices = torch.sort(probs, descending=True)

    if 0.0 < config.top_p < 1.0:
        cum_probs = torch.cumsum(top_probs, dim=-1)
        keep = (cum_probs - top_probs) < config.top_p
        keep[0] = True
        top_probs = torch.where(keep, top_probs, torch.zeros_like(top_probs))

    total = top_probs.sum()
    if float(total.item()) <= 0.0:
        return int(torch.argmax(logits).item())

    sampled_pos = torch.multinomial(top_probs / total, num_samples=1)
    return int(top_indices[sampled_pos].item())


@torch.inference_mode()
def torch_generate_stream(
    model: TorchTransformer,
    prompt_tokens: Sequence[int],
    config: SamplerConfig | None = None,
    cache: list[TorchKVCache] | None = None,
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
        is_last = (start + chunk_size) >= len(prompt_list)
        ids = torch.tensor([chunk], dtype=torch.long, device=model.device)
        if is_last:
            logits = model(ids, cache=cache, last_token_only=True)
        else:
            _ = model.forward_hidden(ids, cache=cache)

    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    stats.prefill_seconds = time.perf_counter() - t0

    if logits is None:
        stats.stop_reason = "empty_prompt"
        return

    generated: list[int] = []
    decode_start = time.perf_counter()
    next_token = _torch_sample_next_token(logits[0, -1, :], cfg, recent_tokens=generated)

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

        next_ids = torch.tensor([[next_token]], dtype=torch.long, device=model.device)
        logits = model(next_ids, cache=cache, last_token_only=True)
        next_token = _torch_sample_next_token(logits[0, -1, :], cfg, recent_tokens=generated)

    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    stats.decode_seconds = time.perf_counter() - decode_start
    stats.history_tokens = generated
    _, peak_gb = get_torch_memory_gb(model.device)
    stats.peak_memory_gb = peak_gb
