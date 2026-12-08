from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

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
    GenerationStats,
    ModelConfig,
    SamplerConfig,
    detect_backend,
    ensure_model_downloaded,
    get_device_telemetry,
    load_model_for_backend,
)
from local_agent.rag import LocalRAGIndex
from local_agent.tools import (
    ToolRegistry,
    ToolResult,
    register_filesystem_tools,
    register_python_tool,
    register_rag_tools,
    register_shell_tool,
)

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
MAGENTA = "\033[35m"
BLUE = "\033[34m"


def _fmt_gb(num_bytes: int) -> str:
    return f"{num_bytes / (1024**3):.2f} GB"


def _print_models() -> None:
    print(f"\n{BOLD}Available open-weight models (loaded directly by our custom engine):{RESET}")
    for spec in MODEL_CATALOG.values():
        print(
            f"  {CYAN}{spec.alias:18s}{RESET} {GREEN}[{spec.best_for:20s}]{RESET} "
            f"(~{spec.approx_size_gb:4.1f} GB)  {spec.description}"
        )
        print(f"  {'':18s} {DIM}{spec.repo_id}{RESET}")
    print(
        f"\n{DIM}Tip: You can also pass any local model directory or HuggingFace repo ID via --model.{RESET}\n"
    )


def _interactive_approval(registry: ToolRegistry) -> Any:
    def confirm(tool_name: str, args: dict[str, Any]) -> bool:
        print(f"\n{YELLOW}{BOLD}Permission requested:{RESET} {YELLOW}{tool_name}{RESET}")
        preview = json.dumps(args, indent=2)
        if len(preview) > 500:
            preview = preview[:500] + "\n... (truncated)"
        print(f"{DIM}{preview}{RESET}")
        try:
            ans = input(f"{YELLOW}Allow? [y]es / [n]o / [a]lways auto-approve: {RESET}").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        if ans in ("a", "always"):
            registry.auto_approve = True
            print(f"{GREEN}Auto-approve enabled for this session (/auto to toggle).{RESET}")
            return True
        return ans in ("y", "yes")

    return confirm


def _print_help() -> None:
    print(
        f"""
{BOLD}Slash Commands:{RESET}
  {CYAN}/help{RESET}               Show this help message
  {CYAN}/tools{RESET}              List available local computer tools
  {CYAN}/index [path]{RESET}       Index a folder of notes/docs/code into the local RAG store
  {CYAN}/search <query>{RESET}     Search indexed local documents directly (BM25 + neural embeddings)
  {CYAN}/workspace <path>{RESET}   Switch the agent's workspace directory
  {CYAN}/auto{RESET}               Toggle auto-approve for file writes and shell commands
  {CYAN}/stats{RESET}              Show Apple Silicon GPU memory, token speed, and context usage
  {CYAN}/clear{RESET}              Clear conversation history
  {CYAN}/exit{RESET}               Quit the agent
"""
    )


def _build_runtime(
    model_arg: str,
    models_root: Path,
    workspace_dir: Path,
    auto_approve: bool,
    temperature: float,
    max_tokens: int,
    max_steps: int,
    backend_arg: str = "auto",
) -> tuple[LocalAgent, ToolRegistry, LocalRAGIndex, Path, dict[str, Any]]:
    backend = detect_backend(backend_arg)
    tel = get_device_telemetry(backend)
    print(f"{BOLD}{CYAN}Auralis{RESET} {DIM}(from-scratch Transformer + BPE + Hybrid RAG + Tools){RESET}")
    print(f"{DIM}Backend: {backend} | Device: {tel['device']} | Workspace: {workspace_dir.resolve()}{RESET}")

    t_start = time.perf_counter()
    print(f"{DIM}Resolving model '{model_arg}'...{RESET}")
    model_dir = ensure_model_downloaded(model_arg, models_root=models_root)

    config = ModelConfig.from_json(model_dir / "config.json")
    tokenizer = BPETokenizer.from_file(model_dir / "tokenizer.json")
    model, weight_summary = load_model_for_backend(model_dir, config, backend=backend)
    load_sec = time.perf_counter() - t_start

    quant_label = f"{config.quant_bits}-bit (group {config.quant_group_size})" if config.quant_bits else "full precision"
    print(
        f"{GREEN}Loaded in {load_sec:.2f}s:{RESET} "
        f"{config.model_type} | {config.num_hidden_layers} layers | "
        f"dim={config.hidden_size} | heads={config.num_attention_heads}/{config.num_key_value_heads} | "
        f"vocab={tokenizer.vocab_size:,} | {quant_label} | "
        f"{weight_summary['weight_gb']:.2f} GB ({weight_summary['tensors']} tensors)"
    )

    index_file = workspace_dir / ".local_agent_index.json"
    rag_index = LocalRAGIndex.load(index_file)
    if len(rag_index) > 0:
        print(f"{DIM}Loaded local RAG index: {len(rag_index)} chunks from {index_file.name}{RESET}")

    registry = ToolRegistry()
    registry.auto_approve = auto_approve
    registry.approval_callback = _interactive_approval(registry)

    register_python_tool(registry, workspace_dir=workspace_dir, requires_approval=False)
    register_filesystem_tools(registry, workspace_dir=workspace_dir, require_write_approval=True)
    register_shell_tool(registry, workspace_dir=workspace_dir, requires_approval=True)

    system_prompt = build_system_prompt(registry, workspace_dir)
    agent = LocalAgent(
        model=model,
        tokenizer=tokenizer,
        registry=registry,
        system_prompt=system_prompt,
        config=AgentConfig(
            max_steps=max_steps,
            sampler=SamplerConfig(
                max_tokens=max_tokens,
                temperature=temperature,
            ),
        ),
    )

    register_rag_tools(
        registry,
        rag_index=rag_index,
        index_file=index_file,
        workspace_dir=workspace_dir,
        embed_fn=agent.embed_text,
    )
    agent.memory.update_system_prompt(build_system_prompt(registry, workspace_dir))

    meta = {
        "model_dir": str(model_dir),
        "config": config,
        "weight_summary": weight_summary,
        "backend": backend,
    }
    return agent, registry, rag_index, index_file, meta


def _make_cli_callbacks() -> tuple[AgentCallbacks, dict[str, Any]]:
    state = {"printed_any_text": False, "steps": 0, "total_gen_tokens": 0, "total_decode_s": 0.0}

    def on_text_chunk(chunk: str) -> None:
        if not state["printed_any_text"]:
            sys.stdout.write(f"\n{BOLD}{GREEN}Agent:{RESET} ")
            state["printed_any_text"] = True
        sys.stdout.write(chunk)
        sys.stdout.flush()

    def on_tool_call(tc: ToolCall) -> None:
        if state["printed_any_text"]:
            sys.stdout.write("\n")
            state["printed_any_text"] = False
        arg_preview = json.dumps(tc.arguments)
        if len(arg_preview) > 220:
            arg_preview = arg_preview[:220] + "..."
        print(f"\n{BLUE}{BOLD}[Tool Call]{RESET} {CYAN}{tc.name}{RESET} {DIM}{arg_preview}{RESET}")

    def on_tool_result(res: ToolResult) -> None:
        color = GREEN if res.ok else RED
        status = "ok" if res.ok else ("denied" if res.denied else "error")
        lines = res.output.splitlines()
        preview = "\n".join(lines[:10])
        if len(lines) > 10:
            preview += f"\n... ({len(lines) - 10} more lines)"
        print(f"{color}{BOLD}[Tool Result: {status}]{RESET}\n{DIM}{preview}{RESET}")

    def on_step_end(step: int, stats: GenerationStats) -> None:
        state["steps"] = step
        state["total_gen_tokens"] += stats.generated_tokens
        state["total_decode_s"] += stats.decode_seconds

    def on_status(msg: str) -> None:
        print(f"\n{YELLOW}[Status]{RESET} {msg}")

    return (
        AgentCallbacks(
            on_text_chunk=on_text_chunk,
            on_tool_call=on_tool_call,
            on_tool_result=on_tool_result,
            on_step_end=on_step_end,
            on_status=on_status,
        ),
        state,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="From-scratch Local AI Agent on Apple Silicon (no Ollama, no LangChain)."
    )
    parser.add_argument(
        "--model",
        default="qwen2.5-7b",
        help="Model alias (qwen2.5-7b, qwen2.5-coder-7b, qwen2.5-3b, qwen2.5-1.5b), HF repo ID, or local path.",
    )
    parser.add_argument(
        "--models-dir",
        default=str(Path(__file__).resolve().parent.parent / "models"),
        help="Directory where open-weight model files are cached locally.",
    )
    parser.add_argument(
        "--workspace",
        default=".",
        help="Workspace directory for file, Python, shell, and RAG tools.",
    )
    parser.add_argument(
        "--ask",
        default=None,
        help="Run a single prompt non-interactively and exit.",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Auto-approve file writes and shell commands without prompting.",
    )
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature (default 0.2).")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Max tokens per step (default 2048).")
    parser.add_argument("--max-steps", type=int, default=10, help="Max tool-use steps per request (default 10).")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=("auto", "mlx", "torch"),
        help="Compute backend: auto (MLX on Apple Silicon, PyTorch on Windows/Linux), mlx, or torch.",
    )
    parser.add_argument("--list-models", action="store_true", help="List built-in model aliases and exit.")
    args = parser.parse_args(argv)

    if args.list_models:
        _print_models()
        return 0

    workspace_dir = Path(args.workspace).expanduser().resolve()
    workspace_dir.mkdir(parents=True, exist_ok=True)
    models_root = Path(args.models_dir).expanduser().resolve()

    agent, registry, rag_index, index_file, meta = _build_runtime(
        model_arg=args.model,
        models_root=models_root,
        workspace_dir=workspace_dir,
        auto_approve=args.auto,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_steps=args.max_steps,
        backend_arg=args.backend,
    )

    if args.ask:
        cb, state = _make_cli_callbacks()
        agent.run(args.ask, callbacks=cb)
        if state["printed_any_text"]:
            print()
        if agent.last_stats:
            s = agent.last_stats
            print(
                f"\n{DIM}[steps={state['steps']} | prefill={s.prefill_tps:.1f} tok/s | "
                f"decode={s.decode_tps:.1f} tok/s | peak_gpu={s.peak_memory_gb:.2f} GB]{RESET}"
            )
        return 0

    try:
        import readline
    except ImportError:
        pass

    print(f"\n{DIM}Type your question or coding task. Use /help for commands, /exit to quit.{RESET}")
    if registry.auto_approve:
        print(f"{YELLOW}Auto-approve is ON (file edits & shell commands run without prompting).{RESET}")

    while True:
        try:
            user_text = input(f"\n{BOLD}{MAGENTA}You>{RESET} ").strip()
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print(f"\n{DIM}(Use /exit to quit){RESET}")
            continue

        if not user_text:
            continue

        if user_text in ("/exit", "/quit", "exit", "quit"):
            print(f"{DIM}Goodbye!{RESET}")
            break

        if user_text == "/help":
            _print_help()
            continue

        if user_text == "/tools":
            print(f"\n{BOLD}Registered Local Tools:{RESET}")
            for tool in registry.list_tools():
                gate = f" {YELLOW}[asks permission]{RESET}" if tool.requires_approval else ""
                print(f"  {CYAN}{tool.name:18s}{RESET}{gate} — {tool.description}")
            continue

        if user_text == "/auto":
            registry.auto_approve = not registry.auto_approve
            status = "ON" if registry.auto_approve else "OFF"
            print(f"{YELLOW}Auto-approve is now {status}.{RESET}")
            continue

        if user_text == "/clear":
            agent.memory.clear()
            print(f"{GREEN}Conversation history cleared.{RESET}")
            continue

        if user_text == "/stats":
            tel = get_device_telemetry(meta["backend"])
            ctx_tokens = len(agent.memory.build_prompt_tokens())
            print(
                f"\n{BOLD}Resource & Engine Stats:{RESET}\n"
                f"  Backend:       {tel['backend']}\n"
                f"  Device:        {tel['device']}\n"
                f"  Active GPU:    {tel['active_gb']:.2f} GB\n"
                f"  Peak GPU:      {tel['peak_gb']:.2f} GB\n"
                f"  Context used:  {ctx_tokens} / {agent.config.max_context_tokens} tokens\n"
                f"  RAG chunks:    {len(rag_index)}"
            )
            if agent.last_stats:
                s = agent.last_stats
                print(
                    f"  Last turn:     prefill {s.prefill_tps:.1f} tok/s ({s.prompt_tokens} tok), "
                    f"decode {s.decode_tps:.1f} tok/s ({s.generated_tokens} tok)"
                )
            continue

        if user_text.startswith("/index"):
            arg = user_text[len("/index") :].strip() or "."
            res = registry.execute("index_documents", {"path": arg, "use_embeddings": True})
            print(f"{GREEN if res.ok else RED}{res.output}{RESET}")
            continue

        if user_text.startswith("/search "):
            query = user_text[len("/search ") :].strip()
            res = registry.execute("search_documents", {"query": query, "top_k": 5})
            print(res.output)
            continue

        if user_text.startswith("/workspace "):
            new_ws = Path(user_text[len("/workspace ") :].strip()).expanduser().resolve()
            if not new_ws.is_dir():
                print(f"{RED}Not a directory: {new_ws}{RESET}")
                continue
            workspace_dir = new_ws
            os.chdir(workspace_dir)
            index_file = workspace_dir / ".local_agent_index.json"
            rag_index = LocalRAGIndex.load(index_file)
            register_python_tool(registry, workspace_dir=workspace_dir, requires_approval=False)
            register_filesystem_tools(registry, workspace_dir=workspace_dir, require_write_approval=True)
            register_shell_tool(registry, workspace_dir=workspace_dir, requires_approval=True)
            register_rag_tools(
                registry,
                rag_index=rag_index,
                index_file=index_file,
                workspace_dir=workspace_dir,
                embed_fn=agent.embed_text,
            )
            agent.memory.update_system_prompt(build_system_prompt(registry, workspace_dir))
            print(f"{GREEN}Switched workspace to: {workspace_dir}{RESET}")
            continue

        cb, state = _make_cli_callbacks()
        try:
            agent.run(user_text, callbacks=cb)
        except KeyboardInterrupt:
            print(f"\n{YELLOW}[Interrupted]{RESET}")
            continue

        if state["printed_any_text"]:
            print()
        if agent.last_stats:
            s = agent.last_stats
            tps = (
                state["total_gen_tokens"] / state["total_decode_s"]
                if state["total_decode_s"] > 0
                else s.decode_tps
            )
            print(
                f"{DIM}[steps={state['steps']} | prefill={s.prefill_tps:.1f} tok/s | "
                f"decode={tps:.1f} tok/s | gpu_peak={s.peak_memory_gb:.2f} GB]{RESET}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
