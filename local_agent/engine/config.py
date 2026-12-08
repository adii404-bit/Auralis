from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    eos_token_ids: tuple[int, ...]
    bos_token_id: int | None = None
    quant_bits: int | None = None
    quant_group_size: int | None = None
    rope_scaling: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        hidden_size = int(data["hidden_size"])
        num_heads = int(data["num_attention_heads"])
        num_kv_heads = int(data.get("num_key_value_heads", num_heads))
        head_dim = int(data.get("head_dim", hidden_size // num_heads))

        raw_eos = data.get("eos_token_id", [])
        if isinstance(raw_eos, int):
            eos_ids = (raw_eos,)
        elif isinstance(raw_eos, list):
            eos_ids = tuple(int(x) for x in raw_eos)
        else:
            eos_ids = ()

        quant = data.get("quantization") or data.get("quantization_config") or {}
        quant_bits = quant.get("bits")
        quant_group_size = quant.get("group_size")

        return cls(
            model_type=str(data.get("model_type", "qwen2")),
            vocab_size=int(data["vocab_size"]),
            hidden_size=hidden_size,
            intermediate_size=int(data["intermediate_size"]),
            num_hidden_layers=int(data["num_hidden_layers"]),
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            rope_theta=float(data.get("rope_theta", 1_000_000.0)),
            max_position_embeddings=int(data.get("max_position_embeddings", 32768)),
            tie_word_embeddings=bool(data.get("tie_word_embeddings", False)),
            eos_token_ids=eos_ids,
            bos_token_id=data.get("bos_token_id"),
            quant_bits=int(quant_bits) if quant_bits is not None else None,
            quant_group_size=int(quant_group_size) if quant_group_size is not None else None,
            rope_scaling=data.get("rope_scaling"),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "ModelConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
