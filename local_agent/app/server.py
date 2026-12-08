from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from local_agent.agent import (
    AgentCallbacks,
    AgentConfig,
    LocalAgent,
    ToolCall,
    build_system_prompt,
)
from local_agent.engine import (
    MODEL_CATALOG,
    BPETokenizer,
    DownloadCancelledError,
    GenerationStats,
    ModelConfig,
    SamplerConfig,
    detect_backend,
    ensure_model_downloaded,
    get_device_telemetry,
    load_model_for_backend,
)
from local_agent.engine.weights import resolve_model_spec
from local_agent.rag import LocalRAGIndex
from local_agent.tools import (
    ToolRegistry,
    ToolResult,
    register_filesystem_tools,
    register_python_tool,
    register_rag_tools,
    register_shell_tool,
)

UI_HTML_PATH = Path(__file__).resolve().parent / "ui.html"


def _is_model_cached(alias_or_repo: str, models_root: Path) -> bool:
    try:
        repo_id, local_dir = resolve_model_spec(alias_or_repo)
    except ValueError:
        return False
    if local_dir is not None:
        return True
    target = models_root / repo_id.replace("/", "__")
    return (target / "config.json").exists() and (target / "tokenizer.json").exists() and (
        (target / "model.safetensors").exists() or (target / "model.safetensors.index.json").exists()
    )


def pick_default_model(models_root: Path, backend: str = "mlx") -> str:
    for alias in (
        "qwen2.5-coder-14b",
        "qwen2.5-14b",
        "qwen2.5-coder-7b",
        "qwen2.5-7b",
        "qwen2.5-3b",
        "qwen2.5-3b-bf16",
        "qwen2.5-1.5b-bf16",
        "qwen2.5-1.5b",
    ):
        if _is_model_cached(alias, models_root):
            return alias
    return "qwen2.5-coder-7b" if backend == "mlx" else "qwen2.5-3b-bf16"


class PendingApproval:
    def __init__(self, req_id: str, tool_name: str, arguments: dict[str, Any]) -> None:
        self.req_id = req_id
        self.tool_name = tool_name
        self.arguments = arguments
        self.event = threading.Event()
        self.decision: str = "deny"


class AgentAppRuntime:
    def __init__(
        self,
        model_arg: str | None,
        models_root: Path,
        workspace_dir: Path,
        auto_approve: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        max_steps: int = 10,
        backend_arg: str = "auto",
    ) -> None:
        self.backend = detect_backend(backend_arg)
        self.models_root = models_root.resolve()
        self.workspace_dir = workspace_dir.resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_arg or pick_default_model(self.models_root, backend=self.backend)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_steps = max_steps

        self._lock = threading.RLock()
        self._busy = False
        self._loading_status: str = "Starting engine..."
        self._load_error: str | None = None
        self._download_progress: dict[str, Any] | None = None
        self._download_cancel_event = threading.Event()
        self._stop_event = threading.Event()
        self._active_sse_queue: queue.Queue[tuple[str, dict[str, Any]] | None] | None = None
        self._pending_approvals: dict[str, PendingApproval] = {}

        self.agent: LocalAgent | None = None
        self.registry = ToolRegistry()
        self.registry.auto_approve = auto_approve
        self.registry.approval_callback = self._handle_tool_approval
        self.rag_index = LocalRAGIndex()
        self.index_file = self.workspace_dir / ".local_agent_index.json"
        self.model_info: dict[str, Any] = {}
        self.last_stats: GenerationStats | None = None

        self._mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-gpu")
        self._mlx_executor.submit(self._load_model_internal, self.model_name)

    def _emit(self, event: str, payload: dict[str, Any]) -> None:
        q = self._active_sse_queue
        if q is not None:
            q.put((event, payload))

    def _handle_tool_approval(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        if self.registry.auto_approve:
            return True
        if self._stop_event.is_set():
            return False

        req_id = uuid.uuid4().hex[:10]
        pending = PendingApproval(req_id, tool_name, arguments)
        with self._lock:
            self._pending_approvals[req_id] = pending

        self._emit(
            "approval_request",
            {"id": req_id, "name": tool_name, "arguments": arguments},
        )

        while not pending.event.wait(timeout=0.2):
            if self._stop_event.is_set():
                pending.decision = "deny"
                break

        with self._lock:
            self._pending_approvals.pop(req_id, None)

        if pending.decision == "always":
            self.registry.auto_approve = True
            return True
        return pending.decision == "allow"

    def resolve_approval(self, req_id: str, decision: str) -> bool:
        with self._lock:
            pending = self._pending_approvals.get(req_id)
        if pending is None:
            return False
        pending.decision = decision if decision in ("allow", "always", "deny") else "deny"
        pending.event.set()
        return True

    def _bind_tools(self) -> None:
        self.index_file = self.workspace_dir / ".local_agent_index.json"
        self.rag_index = LocalRAGIndex.load(self.index_file)
        register_python_tool(self.registry, workspace_dir=self.workspace_dir, requires_approval=False)
        register_filesystem_tools(self.registry, workspace_dir=self.workspace_dir, require_write_approval=True)
        register_shell_tool(self.registry, workspace_dir=self.workspace_dir, requires_approval=True)
        embed_fn = self.agent.embed_text if self.agent is not None else None
        register_rag_tools(
            self.registry,
            rag_index=self.rag_index,
            index_file=self.index_file,
            workspace_dir=self.workspace_dir,
            embed_fn=embed_fn,
        )
        if self.agent is not None:
            self.agent.memory.update_system_prompt(
                build_system_prompt(self.registry, self.workspace_dir)
            )

    def _load_model_internal(self, model_arg: str) -> None:
        with self._lock:
            self._busy = True
            self._load_error = None
            self._download_progress = None
            self._download_cancel_event.clear()
            cached = _is_model_cached(model_arg, self.models_root)
            tel = get_device_telemetry(self.backend)
            self._loading_status = (
                f"Loading {model_arg} onto {tel['device']}..."
                if cached
                else f"Downloading {model_arg}..."
            )

        def on_download_progress(info: dict[str, Any]) -> None:
            with self._lock:
                self._download_progress = {"model": model_arg, **info}
                if info.get("total_mb", 0) > 0:
                    self._loading_status = (
                        f"Downloading {model_arg} · {info['percent']:.1f}% "
                        f"({info['downloaded_mb']:.1f} / {info['total_mb']:.1f} MB)"
                    )
                else:
                    self._loading_status = f"Downloading {model_arg} ({info.get('file', '')})..."

        try:
            t0 = time.perf_counter()
            model_dir = ensure_model_downloaded(
                model_arg,
                models_root=self.models_root,
                progress_callback=on_download_progress,
                cancel_event=self._download_cancel_event,
            )
            with self._lock:
                self._download_progress = None
                self._loading_status = f"Initializing {model_arg} layers ({self.backend})..."

            config = ModelConfig.from_json(model_dir / "config.json")
            tokenizer = BPETokenizer.from_file(model_dir / "tokenizer.json")
            model, weight_summary = load_model_for_backend(model_dir, config, backend=self.backend)
            elapsed = time.perf_counter() - t0

            with self._lock:
                prev_messages = list(self.agent.memory.messages) if self.agent is not None else []
                self.model_name = model_arg
                self.agent = LocalAgent(
                    model=model,
                    tokenizer=tokenizer,
                    registry=self.registry,
                    system_prompt="",
                    config=AgentConfig(
                        max_steps=self.max_steps,
                        sampler=SamplerConfig(
                            max_tokens=self.max_tokens,
                            temperature=self.temperature,
                        ),
                    ),
                )
                self.agent.memory.messages = prev_messages
                self._bind_tools()
                self.model_info = {
                    "alias": model_arg,
                    "model_type": config.model_type,
                    "layers": config.num_hidden_layers,
                    "hidden_size": config.hidden_size,
                    "heads": config.num_attention_heads,
                    "kv_heads": config.num_key_value_heads,
                    "vocab_size": tokenizer.vocab_size,
                    "quant": f"{config.quant_bits}-bit" if config.quant_bits else "bf16",
                    "weight_gb": round(weight_summary["weight_gb"], 2),
                    "tensors": weight_summary["tensors"],
                    "load_seconds": round(elapsed, 2),
                }
                self._loading_status = ""
                self._load_error = None
                self._busy = False
        except DownloadCancelledError:
            with self._lock:
                self._download_progress = None
                self._loading_status = ""
                self._load_error = None
                self._busy = False
        except Exception as exc:
            with self._lock:
                self._load_error = f"{type(exc).__name__}: {exc}"
                self._loading_status = ""
                self._download_progress = None
                self._busy = False

    def cancel_download(self) -> tuple[bool, str]:
        with self._lock:
            is_downloading = self._download_progress is not None or bool(self._loading_status)
            self._download_cancel_event.set()
            if is_downloading:
                self._loading_status = "Cancelling download..."
        return True, "Download cancellation requested."

    def switch_model(self, model_arg: str) -> tuple[bool, str]:
        with self._lock:
            if self._busy:
                return False, "Agent is currently busy."
        self._mlx_executor.submit(self._load_model_internal, model_arg)
        return True, f"Loading {model_arg}..."

    def switch_workspace(self, raw_path: str) -> tuple[bool, str]:
        target = Path(raw_path).expanduser().resolve()
        if not target.is_dir():
            return False, f"Directory not found: {raw_path}"
        with self._lock:
            self.workspace_dir = target
            self._bind_tools()
        return True, str(target)

    def pick_folder(self) -> tuple[bool, str]:
        try:
            chosen = ""
            if sys.platform == "darwin":
                script = (
                    f'POSIX path of (choose folder with prompt "Select workspace folder for Auralis" '
                    f'default location POSIX file "{self.workspace_dir}")'
                )
                proc = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=120)
                if proc.returncode == 0:
                    chosen = proc.stdout.strip()
            elif sys.platform == "win32":
                ps_script = (
                    "Add-Type -AssemblyName System.Windows.Forms; "
                    "$f = New-Object System.Windows.Forms.FolderBrowserDialog; "
                    "$f.Description = 'Select workspace folder for Auralis'; "
                    f"$f.SelectedPath = '{str(self.workspace_dir).replace(chr(39), chr(39)*2)}'; "
                    "if ($f.ShowDialog() -eq 'OK') { Write-Output $f.SelectedPath }"
                )
                proc = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", ps_script],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                if proc.returncode == 0:
                    chosen = proc.stdout.strip()
            else:
                if shutil.which("zenity"):
                    proc = subprocess.run(
                        ["zenity", "--file-selection", "--directory", f"--filename={self.workspace_dir}/"],
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    if proc.returncode == 0:
                        chosen = proc.stdout.strip()
                elif shutil.which("kdialog"):
                    proc = subprocess.run(
                        ["kdialog", "--getexistingdirectory", str(self.workspace_dir)],
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    if proc.returncode == 0:
                        chosen = proc.stdout.strip()
                else:
                    import tkinter as tk
                    from tkinter import filedialog

                    root = tk.Tk()
                    root.withdraw()
                    chosen = filedialog.askdirectory(initialdir=str(self.workspace_dir))
                    root.destroy()

            if not chosen:
                return False, "Cancelled"
            return self.switch_workspace(chosen)
        except Exception as exc:
            return False, str(exc)

    def update_settings(
        self,
        auto_approve: bool | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        with self._lock:
            if auto_approve is not None:
                self.registry.auto_approve = bool(auto_approve)
            if temperature is not None:
                self.temperature = max(0.0, min(1.5, float(temperature)))
                if self.agent is not None:
                    self.agent.config.sampler.temperature = self.temperature
            if max_tokens is not None:
                self.max_tokens = max(128, min(4096, int(max_tokens)))
                if self.agent is not None:
                    self.agent.config.sampler.max_tokens = self.max_tokens
                    self.agent.memory.reserve_output_tokens = self.max_tokens

    def clear_history(self) -> None:
        with self._lock:
            if self.agent is not None:
                self.agent.memory.clear()

    def stop_generation(self) -> None:
        self._stop_event.set()
        self._download_cancel_event.set()
        with self._lock:
            for pending in list(self._pending_approvals.values()):
                pending.decision = "deny"
                pending.event.set()

    def index_rag(self, path: str = ".", use_embeddings: bool = True) -> dict[str, Any]:
        with self._lock:
            if self._busy:
                return {"ok": False, "output": "Wait for the current response to finish first."}
            self._busy = True

        def _do_index() -> dict[str, Any]:
            try:
                res = self.registry.execute(
                    "index_documents",
                    {"path": path or ".", "use_embeddings": bool(use_embeddings)},
                )
                return {"ok": res.ok, "output": res.output, "chunks": len(self.rag_index)}
            finally:
                with self._lock:
                    self._busy = False

        return self._mlx_executor.submit(_do_index).result()

    def search_rag(self, query: str, top_k: int = 5) -> dict[str, Any]:
        if not query.strip():
            return {"hits": []}

        def _do_search() -> dict[str, Any]:
            embed_fn = self.agent.embed_text if (self.agent is not None and not self._busy) else None
            if len(self.rag_index) == 0:
                self.rag_index.index_path(self.workspace_dir, embed_fn=None)
            hits = self.rag_index.search(query, top_k=top_k, embed_fn=embed_fn)
            return {
                "hits": [
                    {
                        "path": h.chunk.path,
                        "start_line": h.chunk.start_line,
                        "end_line": h.chunk.end_line,
                        "score": round(h.score, 4),
                        "bm25": round(h.bm25_score, 2),
                        "dense": round(h.dense_score, 3),
                        "text": h.chunk.text[:450],
                    }
                    for h in hits
                ]
            }

        if self._busy:
            hits = self.rag_index.search(query, top_k=top_k, embed_fn=None)
            return {
                "hits": [
                    {
                        "path": h.chunk.path,
                        "start_line": h.chunk.start_line,
                        "end_line": h.chunk.end_line,
                        "score": round(h.score, 4),
                        "bm25": round(h.bm25_score, 2),
                        "dense": 0.0,
                        "text": h.chunk.text[:450],
                    }
                    for h in hits
                ]
            }
        return self._mlx_executor.submit(_do_search).result()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            tel = get_device_telemetry(self.backend)
            active_gb = tel["active_gb"]
            peak_gb = tel["peak_gb"]
            ctx_tokens = 0
            max_ctx = 12288
            if self.agent is not None:
                try:
                    ctx_tokens = len(self.agent.memory.build_prompt_tokens())
                    max_ctx = self.agent.config.max_context_tokens
                except Exception:
                    ctx_tokens = 0

            catalog = [
                {
                    "alias": spec.alias,
                    "repo_id": spec.repo_id,
                    "description": spec.description,
                    "best_for": spec.best_for,
                    "size_gb": spec.approx_size_gb,
                    "downloaded": _is_model_cached(spec.alias, self.models_root),
                }
                for spec in MODEL_CATALOG.values()
            ]
            return {
                "ready": self.agent is not None and not self._loading_status,
                "busy": self._busy,
                "loading_status": self._loading_status,
                "load_error": self._load_error,
                "download_progress": self._download_progress,
                "backend": self.backend,
                "device": tel["device"],
                "platform": sys.platform,
                "model": self.model_name,
                "model_info": self.model_info,
                "models": catalog,
                "workspace": str(self.workspace_dir),
                "auto_approve": self.registry.auto_approve,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "rag_chunks": len(self.rag_index),
                "gpu_active_gb": round(active_gb, 2),
                "gpu_peak_gb": round(peak_gb, 2),
                "context_tokens": ctx_tokens,
                "max_context_tokens": max_ctx,
                "last_decode_tps": round(self.last_stats.decode_tps, 1) if self.last_stats else 0.0,
                "last_prefill_tps": round(self.last_stats.prefill_tps, 1) if self.last_stats else 0.0,
                "tools": [
                    {
                        "name": t.name,
                        "description": t.description,
                        "requires_approval": t.requires_approval,
                    }
                    for t in self.registry.list_tools()
                ],
            }

    def start_chat_stream(self, user_message: str) -> queue.Queue[tuple[str, dict[str, Any]] | None]:
        q: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()

        with self._lock:
            if self.agent is None:
                q.put(("error", {"message": self._loading_status or "Model is not loaded yet."}))
                q.put(None)
                return q
            if self._busy:
                q.put(("error", {"message": "Agent is busy processing another request."}))
                q.put(None)
                return q
            self._busy = True
            self._stop_event.clear()
            self._active_sse_queue = q

        def worker() -> None:
            try:
                assert self.agent is not None

                def on_text_chunk(chunk: str) -> None:
                    q.put(("token", {"text": chunk}))

                def on_tool_call(tc: ToolCall) -> None:
                    q.put(("tool_call", {"name": tc.name, "arguments": tc.arguments}))

                def on_tool_result(res: ToolResult) -> None:
                    q.put(
                        (
                            "tool_result",
                            {
                                "name": res.tool_name,
                                "ok": res.ok,
                                "denied": res.denied,
                                "output": res.output,
                            },
                        )
                    )

                def on_step_end(step: int, stats: GenerationStats) -> None:
                    self.last_stats = stats
                    tel = get_device_telemetry(self.backend)
                    q.put(
                        (
                            "stats",
                            {
                                "step": step,
                                "prefill_tps": round(stats.prefill_tps, 1),
                                "decode_tps": round(stats.decode_tps, 1),
                                "generated_tokens": stats.generated_tokens,
                                "peak_gpu_gb": round(stats.peak_memory_gb, 2),
                                "active_gpu_gb": tel["active_gb"],
                            },
                        )
                    )

                def on_status(msg: str) -> None:
                    q.put(("status", {"message": msg}))

                cb = AgentCallbacks(
                    on_text_chunk=on_text_chunk,
                    on_tool_call=on_tool_call,
                    on_tool_result=on_tool_result,
                    on_step_end=on_step_end,
                    on_status=on_status,
                )
                self.agent.run(user_message, callbacks=cb, stop_event=self._stop_event)
                q.put(("done", {"cancelled": self._stop_event.is_set()}))
            except Exception as exc:
                q.put(("error", {"message": f"{type(exc).__name__}: {exc}"}))
            finally:
                with self._lock:
                    self._busy = False
                    self._active_sse_queue = None
                q.put(None)

        self._mlx_executor.submit(worker)
        return q


def _make_handler(runtime: AgentAppRuntime):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            if os.environ.get("LOCAL_AGENT_DEBUG"):
                super().log_message(format, *args)

        def _send_json(self, data: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                html = UI_HTML_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html)
                return

            if path == "/api/status":
                self._send_json(runtime.get_status())
                return

            if path == "/api/health":
                self._send_json({"ok": True})
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json()
            except Exception:
                self._send_json({"error": "Invalid JSON body"}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/chat":
                message = str(body.get("message", "")).strip()
                if not message:
                    self._send_json({"error": "Empty message"}, status=HTTPStatus.BAD_REQUEST)
                    return

                q = runtime.start_chat_stream(message)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                try:
                    while True:
                        item = q.get()
                        if item is None:
                            break
                        event_name, payload = item
                        frame = f"event: {event_name}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
                        self.wfile.write(frame)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    runtime.stop_generation()
                return

            if path == "/api/approve":
                ok = runtime.resolve_approval(
                    str(body.get("id", "")),
                    str(body.get("decision", "deny")),
                )
                self._send_json({"ok": ok})
                return

            if path == "/api/stop":
                runtime.stop_generation()
                self._send_json({"ok": True})
                return

            if path == "/api/clear":
                runtime.clear_history()
                self._send_json({"ok": True})
                return

            if path == "/api/settings":
                runtime.update_settings(
                    auto_approve=body.get("auto_approve"),
                    temperature=body.get("temperature"),
                    max_tokens=body.get("max_tokens"),
                )
                self._send_json(runtime.get_status())
                return

            if path == "/api/model":
                ok, msg = runtime.switch_model(str(body.get("model", "")))
                self._send_json({"ok": ok, "message": msg})
                return

            if path == "/api/model/cancel":
                ok, msg = runtime.cancel_download()
                self._send_json({"ok": ok, "message": msg})
                return

            if path == "/api/workspace":
                ok, msg = runtime.switch_workspace(str(body.get("path", "")))
                self._send_json({"ok": ok, "workspace": msg})
                return

            if path == "/api/pick_folder":
                ok, msg = runtime.pick_folder()
                self._send_json({"ok": ok, "workspace": msg})
                return

            if path == "/api/rag/index":
                res = runtime.index_rag(
                    path=str(body.get("path", ".")),
                    use_embeddings=bool(body.get("use_embeddings", True)),
                )
                self._send_json(res)
                return

            if path == "/api/rag/search":
                res = runtime.search_rag(
                    query=str(body.get("query", "")),
                    top_k=int(body.get("top_k", 5)),
                )
                self._send_json(res)
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return Handler


def find_free_port(preferred: int = 8765) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


def start_server(
    runtime: AgentAppRuntime,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> tuple[ThreadingHTTPServer, int]:
    actual_port = find_free_port(port) if port != 0 else find_free_port(8765)
    server = ThreadingHTTPServer((host, actual_port), _make_handler(runtime))
    server.daemon_threads = True
    return server, actual_port
