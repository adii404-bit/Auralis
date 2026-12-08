from __future__ import annotations

import importlib.util
import os
import platform
import sys
from pathlib import Path
from typing import Any, Iterator, Sequence

from .config import ModelConfig
from .types import GenerationStats, SamplerConfig


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def detect_backend(preferred: str = "auto") -> str:
    choice = (preferred or os.environ.get("LOCAL_AGENT_BACKEND") or "auto").strip().lower()
    if choice in ("mlx", "torch"):
        if not _has_module(choice):
            raise RuntimeError(
                f"Requested backend '{choice}' is not installed. "
                f"Install it with: uv pip install {choice}"
            )
        return choice

    is_apple_silicon = sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")
    if is_apple_silicon and _has_module("mlx"):
        return "mlx"
    if _has_module("torch"):
        return "torch"
    if _has_module("mlx"):
        return "mlx"

    raise RuntimeError(
        "No tensor backend found. Install 'mlx' (macOS Apple Silicon) or 'torch' (Windows/Linux)."
    )


def get_device_telemetry(backend: str) -> dict[str, Any]:
    if backend == "mlx":
        import mlx.core as mx

        active = (mx.get_active_memory() / (1024**3)) if hasattr(mx, "get_active_memory") else 0.0
        peak = (mx.get_peak_memory() / (1024**3)) if hasattr(mx, "get_peak_memory") else 0.0
        return {
            "backend": "mlx",
            "device": str(mx.default_device()),
            "active_gb": round(active, 2),
            "peak_gb": round(peak, 2),
        }

    if backend == "torch":
        import torch

        from .torch_backend import get_torch_memory_gb, select_torch_device

        dev = select_torch_device()
        if dev.type == "cuda":
            label = f"CUDA ({torch.cuda.get_device_name(dev)})"
        elif dev.type == "mps":
            label = "Apple MPS (PyTorch)"
        else:
            label = f"CPU ({platform.processor() or platform.machine()})"
        active, peak = get_torch_memory_gb(dev)
        return {
            "backend": "torch",
            "device": label,
            "active_gb": round(active, 2),
            "peak_gb": round(peak, 2),
        }

    return {"backend": backend, "device": "unknown", "active_gb": 0.0, "peak_gb": 0.0}


def load_model_for_backend(
    model_dir: str | Path,
    config: ModelConfig,
    backend: str,
) -> tuple[Any, dict[str, Any]]:
    if backend == "mlx":
        from .model import Transformer
        from .weights import load_model_weights

        weights, summary = load_model_weights(model_dir)
        model = Transformer(config, weights)
        del weights
        return model, summary

    if backend == "torch":
        from .torch_backend import (
            TorchTransformer,
            load_model_weights_torch,
            select_torch_device,
        )

        device = select_torch_device()
        weights, summary = load_model_weights_torch(model_dir, device=device)
        model = TorchTransformer(config, weights, device=device)
        del weights
        return model, summary

    raise ValueError(f"Unsupported backend: {backend}")


def stream_generate(
    model: Any,
    prompt_tokens: Sequence[int],
    config: SamplerConfig | None = None,
    cache: Any = None,
    stats_out: GenerationStats | None = None,
) -> Iterator[int]:
    if getattr(model, "backend_name", "mlx") == "torch":
        from .torch_backend import torch_generate_stream

        return torch_generate_stream(
            model,
            prompt_tokens,
            config=config,
            cache=cache,
            stats_out=stats_out,
        )

    from .sampler import generate_stream

    return generate_stream(
        model,
        prompt_tokens,
        config=config,
        cache=cache,
        stats_out=stats_out,
    )
