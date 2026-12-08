from __future__ import annotations

import json
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ProgressCallback = Callable[[dict[str, Any]], None]


class DownloadCancelledError(Exception):
    pass


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    repo_id: str
    description: str
    approx_size_gb: float
    best_for: str = "General"
    chat_format: str = "chatml"


MODEL_CATALOG: dict[str, ModelSpec] = {
    "qwen2.5-coder-7b": ModelSpec(
        alias="qwen2.5-coder-7b",
        repo_id="mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
        description="Qwen2.5 Coder 7B (4-bit) — Fast & strong coding + tool use (~4.3 GB)",
        approx_size_gb=4.3,
        best_for="Coding (Fast)",
    ),
    "qwen2.5-7b": ModelSpec(
        alias="qwen2.5-7b",
        repo_id="mlx-community/Qwen2.5-7B-Instruct-4bit",
        description="Qwen2.5 7B Instruct (4-bit) — Smart all-rounder for Q&A, reasoning, RAG & coding (~4.3 GB)",
        approx_size_gb=4.3,
        best_for="All-Rounder",
    ),
    "qwen2.5-coder-14b": ModelSpec(
        alias="qwen2.5-coder-14b",
        repo_id="mlx-community/Qwen2.5-Coder-14B-Instruct-4bit",
        description="Qwen2.5 Coder 14B (4-bit) — Best local coding accuracy for 16 GB Mac (~8.3 GB)",
        approx_size_gb=8.3,
        best_for="Best Coding",
    ),
    "qwen2.5-14b": ModelSpec(
        alias="qwen2.5-14b",
        repo_id="mlx-community/Qwen2.5-14B-Instruct-4bit",
        description="Qwen2.5 14B Instruct (4-bit) — Highest general reasoning & Q&A for 16 GB Mac (~8.3 GB)",
        approx_size_gb=8.3,
        best_for="Best Research & Q&A",
    ),
    "qwen2.5-3b": ModelSpec(
        alias="qwen2.5-3b",
        repo_id="mlx-community/Qwen2.5-3B-Instruct-4bit",
        description="Qwen2.5 3B Instruct (4-bit) — Lightweight & fast (~1.7 GB)",
        approx_size_gb=1.7,
        best_for="Basic Tasks (Fast)",
    ),
    "qwen2.5-1.5b": ModelSpec(
        alias="qwen2.5-1.5b",
        repo_id="mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        description="Qwen2.5 1.5B Instruct (4-bit) — Minimal footprint (~0.9 GB)",
        approx_size_gb=0.9,
        best_for="Ultra-Light",
    ),
    "qwen2.5-1.5b-bf16": ModelSpec(
        alias="qwen2.5-1.5b-bf16",
        repo_id="Qwen/Qwen2.5-1.5B-Instruct",
        description="Qwen2.5 1.5B Instruct (BF16) — Lightweight full-precision for Windows/Linux/macOS (~3.1 GB)",
        approx_size_gb=3.1,
        best_for="Basic (Win/Linux)",
    ),
    "qwen2.5-3b-bf16": ModelSpec(
        alias="qwen2.5-3b-bf16",
        repo_id="Qwen/Qwen2.5-3B-Instruct",
        description="Qwen2.5 3B Instruct (BF16) — Full-precision upstream Qwen weights (~6.2 GB)",
        approx_size_gb=6.2,
        best_for="All-Rounder (BF16)",
    ),
    "qwen2.5-7b-bf16": ModelSpec(
        alias="qwen2.5-7b-bf16",
        repo_id="Qwen/Qwen2.5-7B-Instruct",
        description="Qwen2.5 7B Instruct (BF16) — Full-precision 7B for 16GB+ CUDA GPUs (~15 GB)",
        approx_size_gb=15.2,
        best_for="Research (CUDA 16GB+)",
    ),
}


def inspect_safetensors_header(path: str | Path) -> dict[str, Any]:
    with Path(path).open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Invalid safetensors file (too short): {path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header_json = f.read(header_len)
        return json.loads(header_json.decode("utf-8"))


def _hf_resolve_url(repo_id: str, filename: str) -> str:
    return f"https://huggingface.co/{repo_id}/resolve/main/{filename}"


def _download_file(
    url: str,
    dest: Path,
    label: str = "",
    progress_callback: ProgressCallback | None = None,
    file_index: int = 1,
    total_files: int = 1,
    cancel_event: threading.Event | None = None,
) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise DownloadCancelledError("Download cancelled.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "local-ai-agent/0.2 (from-scratch-engine)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            chunk_size = 256 * 1024
            name = label or dest.name
            t_start = time.perf_counter()
            last_emit = 0.0

            def emit_progress(force: bool = False) -> None:
                nonlocal last_emit
                now = time.perf_counter()
                if not force and (now - last_emit) < 0.12:
                    return
                last_emit = now
                elapsed = max(now - t_start, 1e-6)
                speed_bps = downloaded / elapsed
                pct = (downloaded / total * 100.0) if total > 0 else 0.0
                remaining = max(0, total - downloaded)
                eta_s = (remaining / speed_bps) if (total > 0 and speed_bps > 1.0) else 0.0
                if progress_callback is not None:
                    progress_callback(
                        {
                            "file": name,
                            "file_index": file_index,
                            "total_files": total_files,
                            "downloaded_bytes": downloaded,
                            "total_bytes": total,
                            "downloaded_mb": round(downloaded / (1024**2), 1),
                            "total_mb": round(total / (1024**2), 1),
                            "percent": round(min(100.0, pct), 1),
                            "speed_mbps": round(speed_bps / (1024**2), 1),
                            "eta_seconds": int(eta_s),
                        }
                    )

            emit_progress(force=True)
            with tmp_path.open("wb") as out:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise DownloadCancelledError("Download cancelled.")
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    emit_progress(force=False)
                    if total > 0:
                        pct = (downloaded / total) * 100.0
                        mb_done = downloaded / (1024**2)
                        mb_tot = total / (1024**2)
                        sys.stderr.write(
                            f"\r  Downloading {name}: {mb_done:6.1f} / {mb_tot:6.1f} MB ({pct:5.1f}%)"
                        )
                        sys.stderr.flush()

            if cancel_event is not None and cancel_event.is_set():
                raise DownloadCancelledError("Download cancelled.")

            emit_progress(force=True)
            if total > 0:
                sys.stderr.write("\n")
                sys.stderr.flush()

        tmp_path.replace(dest)
    except DownloadCancelledError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _try_download_optional(
    repo_id: str,
    filename: str,
    dest: Path,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> bool:
    if dest.exists():
        return True
    try:
        _download_file(
            _hf_resolve_url(repo_id, filename),
            dest,
            label=filename,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
        return True
    except urllib.error.HTTPError as err:
        if err.code == 404:
            return False
        raise


def resolve_model_spec(model_name_or_path: str) -> tuple[str, Path | None]:
    candidate = Path(model_name_or_path).expanduser()
    if candidate.is_dir() and (candidate / "config.json").exists():
        return candidate.name, candidate.resolve()

    if model_name_or_path in MODEL_CATALOG:
        return MODEL_CATALOG[model_name_or_path].repo_id, None

    if "/" in model_name_or_path:
        return model_name_or_path, None

    available = ", ".join(MODEL_CATALOG.keys())
    raise ValueError(
        f"Unknown model '{model_name_or_path}'. Use a catalog alias ({available}), "
        f"a HuggingFace repo ID (org/name), or a local model directory."
    )


def ensure_model_downloaded(
    model_name_or_path: str,
    models_root: str | Path = "models",
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    repo_id, local_dir = resolve_model_spec(model_name_or_path)
    if local_dir is not None:
        return local_dir

    safe_dir_name = repo_id.replace("/", "__")
    model_dir = Path(models_root) / safe_dir_name
    model_dir.mkdir(parents=True, exist_ok=True)

    for required_file in ("config.json", "tokenizer.json"):
        target = model_dir / required_file
        if not target.exists():
            _download_file(
                _hf_resolve_url(repo_id, required_file),
                target,
                label=required_file,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )

    _try_download_optional(
        repo_id,
        "tokenizer_config.json",
        model_dir / "tokenizer_config.json",
        cancel_event=cancel_event,
    )

    index_path = model_dir / "model.safetensors.index.json"
    single_path = model_dir / "model.safetensors"

    if index_path.exists() or _try_download_optional(
        repo_id,
        "model.safetensors.index.json",
        index_path,
        cancel_event=cancel_event,
    ):
        with index_path.open("r", encoding="utf-8") as f:
            index_data = json.load(f)
        shard_files = sorted(set(index_data["weight_map"].values()))
        total_shards = len(shard_files)
        for idx, shard in enumerate(shard_files, start=1):
            shard_path = model_dir / shard
            if not shard_path.exists():
                _download_file(
                    _hf_resolve_url(repo_id, shard),
                    shard_path,
                    label=shard,
                    progress_callback=progress_callback,
                    file_index=idx,
                    total_files=total_shards,
                    cancel_event=cancel_event,
                )
    else:
        if not single_path.exists():
            _download_file(
                _hf_resolve_url(repo_id, "model.safetensors"),
                single_path,
                label="model.safetensors",
                progress_callback=progress_callback,
                file_index=1,
                total_files=1,
                cancel_event=cancel_event,
            )

    return model_dir


def load_model_weights(model_dir: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    import mlx.core as mx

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

    weights: dict[str, mx.array] = {}
    total_tensors = 0
    total_bytes = 0

    for shard in shard_files:
        header = inspect_safetensors_header(shard)
        for name, info in header.items():
            if name == "__metadata__":
                continue
            offsets = info.get("data_offsets", [0, 0])
            total_bytes += max(0, offsets[1] - offsets[0])
            total_tensors += 1

        loaded = mx.load(str(shard))
        if not isinstance(loaded, dict):
            raise ValueError(f"Unexpected safetensors payload in {shard}")
        weights.update(loaded)

    summary = {
        "shards": len(shard_files),
        "tensors": total_tensors,
        "weight_gb": total_bytes / (1024**3),
    }
    return weights, summary
