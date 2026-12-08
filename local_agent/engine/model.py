from __future__ import annotations

import math
from typing import Sequence

import mlx.core as mx

from .config import ModelConfig


def rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    x_f32 = x.astype(mx.float32)
    inv_rms = mx.rsqrt(mx.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms).astype(x.dtype) * weight


def silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def apply_rope(
    x: mx.array,
    offset: int,
    head_dim: int,
    theta: float,
) -> mx.array:
    seq_len = x.shape[2]
    half = head_dim // 2

    idx = mx.arange(0, head_dim, 2, dtype=mx.float32)
    inv_freq = 1.0 / (theta ** (idx / float(head_dim)))

    positions = mx.arange(offset, offset + seq_len, dtype=mx.float32)
    angles = positions[:, None] * inv_freq[None, :]

    cos = mx.cos(angles)[None, None, :, :]
    sin = mx.sin(angles)[None, None, :, :]

    x_f32 = x.astype(mx.float32)
    x1 = x_f32[..., :half]
    x2 = x_f32[..., half:]

    rotated = mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    return rotated.astype(x.dtype)


class LinearLayer:
    def __init__(
        self,
        weight: mx.array,
        bias: mx.array | None = None,
        scales: mx.array | None = None,
        biases: mx.array | None = None,
        bits: int = 4,
        group_size: int = 64,
    ) -> None:
        self.weight = weight
        self.bias = bias
        self.scales = scales
        self.biases = biases
        self.bits = bits
        self.group_size = group_size
        self.is_quantized = scales is not None

    @classmethod
    def from_weights(
        cls,
        weights: dict[str, mx.array],
        prefix: str,
        config: ModelConfig,
    ) -> "LinearLayer":
        w = weights[f"{prefix}.weight"]
        bias = weights.get(f"{prefix}.bias")
        scales = weights.get(f"{prefix}.scales")
        q_biases = weights.get(f"{prefix}.biases")
        bits = config.quant_bits or 4
        group_size = config.quant_group_size or 64
        return cls(
            weight=w,
            bias=bias,
            scales=scales,
            biases=q_biases,
            bits=bits,
            group_size=group_size,
        )

    def __call__(self, x: mx.array) -> mx.array:
        if self.is_quantized:
            out = mx.quantized_matmul(
                x,
                self.weight,
                self.scales,
                self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
            )
        else:
            out = mx.matmul(x, self.weight.T)

        if self.bias is not None:
            out = out + self.bias
        return out


class EmbeddingLayer:
    def __init__(
        self,
        weight: mx.array,
        scales: mx.array | None = None,
        biases: mx.array | None = None,
        bits: int = 4,
        group_size: int = 64,
    ) -> None:
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.bits = bits
        self.group_size = group_size
        self.is_quantized = scales is not None

    @classmethod
    def from_weights(
        cls,
        weights: dict[str, mx.array],
        prefix: str,
        config: ModelConfig,
    ) -> "EmbeddingLayer":
        return cls(
            weight=weights[f"{prefix}.weight"],
            scales=weights.get(f"{prefix}.scales"),
            biases=weights.get(f"{prefix}.biases"),
            bits=config.quant_bits or 4,
            group_size=config.quant_group_size or 64,
        )

    def __call__(self, token_ids: mx.array) -> mx.array:
        if self.is_quantized:
            w_rows = self.weight[token_ids]
            s_rows = self.scales[token_ids]
            b_rows = self.biases[token_ids] if self.biases is not None else None
            return mx.dequantize(
                w_rows,
                s_rows,
                b_rows,
                group_size=self.group_size,
                bits=self.bits,
            )
        return self.weight[token_ids]

    def as_linear(self, x: mx.array) -> mx.array:
        if self.is_quantized:
            return mx.quantized_matmul(
                x,
                self.weight,
                self.scales,
                self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
            )
        return mx.matmul(x, self.weight.T)


class KVCache:
    STEP = 256

    def __init__(self) -> None:
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0

    def update_and_fetch(
        self,
        new_keys: mx.array,
        new_values: mx.array,
    ) -> tuple[mx.array, mx.array]:
        prev = self.offset
        seq_len = new_keys.shape[2]
        needed = prev + seq_len

        if self.keys is None or needed > self.keys.shape[2]:
            batch, kv_heads, _, head_dim = new_keys.shape
            n_steps = (needed + self.STEP - 1) // self.STEP
            new_cap = n_steps * self.STEP
            k_buf = mx.zeros((batch, kv_heads, new_cap, head_dim), dtype=new_keys.dtype)
            v_buf = mx.zeros((batch, kv_heads, new_cap, head_dim), dtype=new_values.dtype)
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


def build_causal_mask(q_len: int, kv_len: int, dtype: mx.Dtype) -> mx.array:
    q_pos = mx.arange(kv_len - q_len, kv_len)[:, None]
    k_pos = mx.arange(kv_len)[None, :]
    allowed = k_pos <= q_pos
    mask = mx.where(allowed, mx.array(0.0, dtype=dtype), mx.array(-1e9, dtype=dtype))
    return mask[None, None, :, :]


def naive_gqa_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    scale: float,
    mask: mx.array | None = None,
) -> mx.array:
    num_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    if num_heads != num_kv_heads:
        repeats = num_heads // num_kv_heads
        k = mx.repeat(k, repeats, axis=1)
        v = mx.repeat(v, repeats, axis=1)

    scores = mx.matmul(q.astype(mx.float32), mx.swapaxes(k.astype(mx.float32), -2, -1)) * scale
    if mask is not None:
        scores = scores + mask.astype(mx.float32)
    probs = mx.softmax(scores, axis=-1)
    out = mx.matmul(probs, v.astype(mx.float32))
    return out.astype(q.dtype)


class AttentionBlock:
    def __init__(
        self,
        config: ModelConfig,
        weights: dict[str, mx.array],
        prefix: str,
        use_fused_sdpa: bool = True,
    ) -> None:
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.rope_theta = config.rope_theta
        self.rms_norm_eps = config.rms_norm_eps
        self.use_fused_sdpa = use_fused_sdpa

        self.q_proj = LinearLayer.from_weights(weights, f"{prefix}.q_proj", config)
        self.k_proj = LinearLayer.from_weights(weights, f"{prefix}.k_proj", config)
        self.v_proj = LinearLayer.from_weights(weights, f"{prefix}.v_proj", config)
        self.o_proj = LinearLayer.from_weights(weights, f"{prefix}.o_proj", config)

        self.q_norm_weight = weights.get(f"{prefix}.q_norm.weight")
        self.k_norm_weight = weights.get(f"{prefix}.k_norm.weight")

    def __call__(self, x: mx.array, cache: KVCache | None = None) -> mx.array:
        batch, seq_len, _ = x.shape

        q = self.q_proj(x).reshape(batch, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(batch, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(batch, seq_len, self.num_kv_heads, self.head_dim)

        if self.q_norm_weight is not None:
            q = rms_norm(q, self.q_norm_weight, self.rms_norm_eps)
        if self.k_norm_weight is not None:
            k = rms_norm(k, self.k_norm_weight, self.rms_norm_eps)

        q = mx.transpose(q, (0, 2, 1, 3))
        k = mx.transpose(k, (0, 2, 1, 3))
        v = mx.transpose(v, (0, 2, 1, 3))

        offset = cache.offset if cache is not None else 0
        q = apply_rope(q, offset=offset, head_dim=self.head_dim, theta=self.rope_theta)
        k = apply_rope(k, offset=offset, head_dim=self.head_dim, theta=self.rope_theta)

        if cache is not None:
            k, v = cache.update_and_fetch(k, v)

        kv_len = k.shape[2]
        if self.use_fused_sdpa and hasattr(mx.fast, "scaled_dot_product_attention"):
            if seq_len == 1:
                mask = None
            elif offset == 0:
                mask = "causal"
            else:
                mask = build_causal_mask(seq_len, kv_len, q.dtype)
            attn_out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=mask
            )
        else:
            mask = build_causal_mask(seq_len, kv_len, q.dtype) if seq_len > 1 else None
            attn_out = naive_gqa_attention(q, k, v, scale=self.scale, mask=mask)

        attn_out = mx.transpose(attn_out, (0, 2, 1, 3)).reshape(
            batch, seq_len, self.num_heads * self.head_dim
        )
        return self.o_proj(attn_out)


class SwiGLUMLP:
    def __init__(self, config: ModelConfig, weights: dict[str, mx.array], prefix: str) -> None:
        self.gate_proj = LinearLayer.from_weights(weights, f"{prefix}.gate_proj", config)
        self.up_proj = LinearLayer.from_weights(weights, f"{prefix}.up_proj", config)
        self.down_proj = LinearLayer.from_weights(weights, f"{prefix}.down_proj", config)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock:
    def __init__(
        self,
        config: ModelConfig,
        weights: dict[str, mx.array],
        layer_idx: int,
        use_fused_sdpa: bool = True,
    ) -> None:
        prefix = f"model.layers.{layer_idx}"
        self.eps = config.rms_norm_eps
        self.input_layernorm = weights[f"{prefix}.input_layernorm.weight"]
        self.post_attention_layernorm = weights[f"{prefix}.post_attention_layernorm.weight"]
        self.self_attn = AttentionBlock(
            config, weights, f"{prefix}.self_attn", use_fused_sdpa=use_fused_sdpa
        )
        self.mlp = SwiGLUMLP(config, weights, f"{prefix}.mlp")

    def __call__(self, x: mx.array, cache: KVCache | None = None) -> mx.array:
        x = x + self.self_attn(rms_norm(x, self.input_layernorm, self.eps), cache=cache)
        x = x + self.mlp(rms_norm(x, self.post_attention_layernorm, self.eps))
        return x


class Transformer:
    def __init__(
        self,
        config: ModelConfig,
        weights: dict[str, mx.array],
        use_fused_sdpa: bool = True,
    ) -> None:
        self.config = config
        self.embed_tokens = EmbeddingLayer.from_weights(weights, "model.embed_tokens", config)
        self.layers = [
            TransformerBlock(config, weights, i, use_fused_sdpa=use_fused_sdpa)
            for i in range(config.num_hidden_layers)
        ]
        self.norm_weight = weights["model.norm.weight"]

        if "lm_head.weight" in weights:
            self.lm_head: LinearLayer | None = LinearLayer.from_weights(weights, "lm_head", config)
        else:
            self.lm_head = None

    def create_cache(self) -> list[KVCache]:
        return [KVCache() for _ in range(self.config.num_hidden_layers)]

    def forward_hidden(
        self,
        token_ids: mx.array,
        cache: list[KVCache] | None = None,
    ) -> mx.array:
        h = self.embed_tokens(token_ids)
        for i, layer in enumerate(self.layers):
            layer_cache = cache[i] if cache is not None else None
            h = layer(h, cache=layer_cache)
        return rms_norm(h, self.norm_weight, self.config.rms_norm_eps)

    def __call__(
        self,
        token_ids: mx.array,
        cache: list[KVCache] | None = None,
        last_token_only: bool = False,
    ) -> mx.array:
        h = self.forward_hidden(token_ids, cache=cache)
        if last_token_only:
            h = h[:, -1:, :]
        if self.lm_head is not None:
            return self.lm_head(h)
        return self.embed_tokens.as_linear(h)

    def embed(self, token_ids: Sequence[int]) -> list[float]:
        if not token_ids:
            return [0.0] * self.config.hidden_size
        ids = mx.array([list(token_ids)], dtype=mx.int32)
        h = self.forward_hidden(ids, cache=None)
        pooled = mx.mean(h[0].astype(mx.float32), axis=0)
        norm = mx.sqrt(mx.sum(pooled * pooled) + 1e-12)
        vec = pooled / norm
        mx.eval(vec)
        return vec.tolist()
