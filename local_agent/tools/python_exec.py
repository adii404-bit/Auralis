from __future__ import annotations

import ast
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .registry import Tool, ToolRegistry


def _maybe_wrap_last_expr(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        return code
    last_val = tree.body[-1].value
    if (
        isinstance(last_val, ast.Call)
        and isinstance(last_val.func, ast.Name)
        and last_val.func.id == "print"
    ):
        return code

    lines = code.splitlines()
    last_node = tree.body[-1]
    start_line = last_node.lineno - 1
    end_line = (last_node.end_lineno or last_node.lineno)
    expr_src = "\n".join(lines[start_line:end_line]).strip()
    if not expr_src:
        return code
    prefix = "\n".join(lines[:start_line])
    wrapped = f"_last_expr_result = ({expr_src})\nif _last_expr_result is not None:\n    print(repr(_last_expr_result))\n"
    return (prefix + "\n" + wrapped) if prefix else wrapped


def register_python_tool(
    registry: ToolRegistry,
    workspace_dir: Path,
    requires_approval: bool = False,
) -> None:
    def run_python(code: str, timeout: int = 20) -> str:
        timeout = max(1, min(int(timeout), 120))
        workspace_dir.mkdir(parents=True, exist_ok=True)
        runnable_code = _maybe_wrap_last_expr(code)

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            prefix="agent_py_",
            dir=str(workspace_dir),
            delete=False,
            encoding="utf-8",
        ) as tmp:
            tmp.write(runnable_code)
            tmp_path = Path(tmp.name)

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, str(tmp_path)],
                cwd=str(workspace_dir),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            elapsed = time.perf_counter() - t0
            parts = [f"exit_code: {proc.returncode} ({elapsed:.2f}s)"]
            if proc.stdout.strip():
                parts.append(f"stdout:\n{proc.stdout.rstrip()}")
            if proc.stderr.strip():
                parts.append(f"stderr:\n{proc.stderr.rstrip()}")
            if not proc.stdout.strip() and not proc.stderr.strip():
                parts.append("(no output — remember to use print() to see results)")
            return "\n".join(parts)
        except subprocess.TimeoutExpired:
            return f"Error: Python execution timed out after {timeout}s."
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    registry.register(
        Tool(
            name="run_python",
            description=(
                "Execute Python code locally using your machine's Python interpreter. "
                "Use for math calculations, data analysis, algorithm verification, quick scripts, "
                "or testing code solutions. Always print() final results."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Valid Python 3 source code to run.",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Max execution time in seconds (default 20, max 120).",
                    },
                },
                "required": ["code"],
            },
            handler=run_python,
            requires_approval=requires_approval,
        )
    )
