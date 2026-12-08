# Auralis — Local AI Agent (macOS, Windows & Linux)

Created by **Adi**.

A fully local, tool-using AI agent built **from scratch**—without Ollama, LM Studio, llama.cpp servers, HuggingFace `transformers`, `mlx-lm`, LangChain, or ChromaDB.

Runs natively across **macOS (Apple Silicon Metal GPU via MLX)**, **Windows (NVIDIA CUDA GPU or CPU via PyTorch)**, and **Linux (CUDA / ROCm / CPU via PyTorch)** using the exact same from-scratch Transformer engine, BPE tokenizer, hybrid RAG, tools, and minimalist GUI.

```
User Prompt (Minimalist Desktop App or Terminal CLI)
   │
   ▼
local_agent/agent/      ← From-scratch ReAct loop, ChatML formatter, token-budget memory, <tool_call> parser
   │
   ├──► local_agent/engine/
   │      ├── backend.py       ← Auto-selects MLX (macOS Apple Silicon) or PyTorch (Windows / Linux)
   │      ├── config.py        ← Parses config.json directly
   │      ├── weights.py       ← Pure-stdlib HTTP downloader + binary .safetensors header parser
   │      ├── tokenizer.py     ← Byte-Level BPE tokenizer + UTF-8 safe StreamDecoder (from scratch)
   │      ├── model.py         ← Apple Silicon MLX Transformer (RMSNorm, RoPE, GQA+KVCache, SwiGLU, 4-bit/BF16)
   │      └── torch_backend.py ← Windows/Linux PyTorch Transformer + pure-Python .safetensors + 4-bit unpacker
   │
   ├──► local_agent/rag/
   │      ├── chunker.py       ← Line-aware overlapping code/markdown/text chunker
   │      └── retriever.py     ← Okapi BM25 + neural embeddings (from our own LLM) + Reciprocal Rank Fusion
   │
   └──► local_agent/tools/
          ├── python_exec.py   ← Local Python runner (math, data analysis, testing code)
          ├── filesystem.py    ← Workspace-scoped list/read/write/edit/grep
          ├── shell_exec.py    ← Cross-platform shell runner (macOS/Windows/Linux) with guardrails
          └── rag_tool.py      ← Local document indexing & semantic/lexical search
```

## Quick Start

### macOS (Apple Silicon — MLX Metal GPU)

Double-click **`Auralis.app`** in Finder (or copy it to `/Applications/`), or run:

```bash
open "Auralis.app"
# Install to Applications folder:
cp -R "Auralis.app" /Applications/

# Or launch via Python:
.venv/bin/python app.py
.venv/bin/python app.py --model qwen2.5-7b --workspace /path/to/your/code
```

### Windows (NVIDIA CUDA GPU or CPU — PyTorch)

Double-click **`launch_windows.bat`** (auto-creates `.venv`, installs dependencies, and opens a frameless desktop window via Edge/Chrome), or run in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install regex torch
# (Optional for NVIDIA GPU acceleration: install CUDA build of torch from pytorch.org)
.venv\Scripts\python.exe app.py
```

### Linux (CUDA / ROCm / CPU — PyTorch)

Run **`./launch_linux.sh`**, or:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install regex torch
.venv/bin/python app.py
```

*(Pass `--browser` on any OS to open the minimalist GUI in your default browser tab, or `--backend torch` / `--backend mlx` to force a specific engine.)*

GUI features:
- Real-time token streaming with custom Markdown + copyable code blocks
- Collapsible inline **Tool Call & Result** cards + interactive **Permission Approval** cards (`Allow Once` / `Always Allow` / `Deny`)
- Model switcher, native macOS Finder workspace folder picker, one-click Local RAG indexing & search, dark/light theme toggle, and live Apple Silicon GPU memory & `tok/s` telemetry
- Shortcuts: `⌘B` toggle sidebar · `⌘K` new chat · `Esc` stop generation

### Terminal CLI

```bash
# 1. Start interactive chat (default: Qwen2.5 7B 4-bit, ~4.3 GB)
.venv/bin/python run.py

# 2. Or choose a different open-weight model
.venv/bin/python run.py --list-models
.venv/bin/python run.py --model qwen2.5-coder-7b
.venv/bin/python run.py --model qwen2.5-3b
.venv/bin/python run.py --model qwen2.5-3b-bf16   # unquantized full BF16 weights

# 3. Point the agent at a project directory
.venv/bin/python run.py --workspace /path/to/your/code

# 4. One-shot problem solving from the terminal
.venv/bin/python run.py --auto --ask "Write a Python script to compute the first 20 Fibonacci primes and verify it."
```

## Interactive Commands

Inside the CLI:
- `/help` — Show all commands
- `/tools` — List active computer tools
- `/index [path]` — Index notes/docs/code into the from-scratch hybrid RAG store
- `/search <query>` — Query indexed documents directly
- `/workspace <path>` — Switch working directory
- `/auto` — Toggle auto-approve for file writes and shell commands
- `/stats` — Inspect Apple Silicon GPU memory, token/sec speed, and context usage
- `/clear` — Clear conversation history
- `/exit` — Quit

## Running Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Author & Copyright

Created by **Adi**.

© 2026 Adi. All Rights Reserved. Personal, non-commercial use only — copying, modifying, redistributing, or commercial use without written permission from the author is prohibited.
