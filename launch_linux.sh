#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
    echo "Setting up Python environment for Auralis on Linux..."
    if command -v uv >/dev/null 2>&1; then
        uv sync
    else
        python3 -m venv .venv
        .venv/bin/python -m pip install --upgrade pip
        .venv/bin/python -m pip install regex torch
    fi
fi

exec .venv/bin/python app.py "$@"
