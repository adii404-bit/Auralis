from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

from local_agent.app import AgentAppRuntime, start_server

PROJECT_ROOT = Path(__file__).resolve().parent
APP_BUNDLE = PROJECT_ROOT / "Auralis.app"


def _find_chromium_app_browser() -> str | None:
    if sys.platform == "win32":
        candidates = [
            shutil.which("msedge"),
            shutil.which("chrome"),
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        ]
        for c in candidates:
            if c and Path(c).exists():
                return c
        return None

    for name in ("google-chrome", "chromium", "chromium-browser", "brave-browser", "microsoft-edge"):
        found = shutil.which(name)
        if found:
            return found
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Launch Local AI Agent GUI (macOS, Windows, Linux)."
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model alias (defaults to already-downloaded model, else qwen2.5-3b / qwen2.5-1.5b-bf16).",
    )
    parser.add_argument(
        "--backend",
        default="auto",
        choices=("auto", "mlx", "torch"),
        help="Compute backend: auto (MLX on Apple Silicon, PyTorch on Windows/Linux), mlx, or torch.",
    )
    parser.add_argument(
        "--models-dir",
        default=str(PROJECT_ROOT / "models"),
        help="Local cache folder for open-weight models.",
    )
    parser.add_argument(
        "--workspace",
        default=str(PROJECT_ROOT),
        help="Initial workspace folder for file, Python, shell, and RAG tools.",
    )
    parser.add_argument("--port", type=int, default=8765, help="Local port (default 8765).")
    parser.add_argument("--auto", action="store_true", help="Enable auto-approve for file writes & shell.")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature.")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Max tokens per step.")
    parser.add_argument(
        "--browser",
        action="store_true",
        help="Open the GUI in a normal browser tab instead of a standalone app window.",
    )
    parser.add_argument(
        "--server-only",
        action="store_true",
        help="Run only the local HTTP/SSE server without opening a window.",
    )
    args = parser.parse_args(argv)

    runtime = AgentAppRuntime(
        model_arg=args.model,
        models_root=Path(args.models_dir),
        workspace_dir=Path(args.workspace),
        auto_approve=args.auto,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        backend_arg=args.backend,
    )

    server, port = start_server(runtime, host="127.0.0.1", port=args.port)
    url = f"http://127.0.0.1:{port}"
    print(f"Auralis server running at {url} (backend={runtime.backend})", flush=True)

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    desktop_proc: subprocess.Popen | None = None

    def shutdown(*_args) -> None:
        runtime.stop_generation()
        server.shutdown()
        if desktop_proc is not None and desktop_proc.poll() is None:
            desktop_proc.terminate()

    signal.signal(signal.SIGINT, lambda *_: shutdown())
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: shutdown())

    try:
        if args.server_only:
            while server_thread.is_alive():
                time.sleep(0.25)
        elif args.browser:
            webbrowser.open(url)
            print("Opened in browser. Press Ctrl+C to stop.", flush=True)
            while server_thread.is_alive():
                time.sleep(0.25)
        elif sys.platform == "darwin" and (APP_BUNDLE / "Contents" / "MacOS" / "Auralis").exists():
            env = dict(os.environ)
            env["LOCAL_AGENT_URL"] = url
            binary = APP_BUNDLE / "Contents" / "MacOS" / "Auralis"
            desktop_proc = subprocess.Popen([str(binary)], env=env)
            desktop_proc.wait()
            shutdown()
        else:
            browser_bin = _find_chromium_app_browser()
            if browser_bin:
                desktop_proc = subprocess.Popen(
                    [browser_bin, f"--app={url}", "--window-size=1120,740"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                print("Launched desktop app window. Close window or press Ctrl+C to stop.", flush=True)
                desktop_proc.wait()
                shutdown()
            else:
                webbrowser.open(url)
                print("Opened in default browser. Press Ctrl+C to stop.", flush=True)
                while server_thread.is_alive():
                    time.sleep(0.25)
    except KeyboardInterrupt:
        shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
