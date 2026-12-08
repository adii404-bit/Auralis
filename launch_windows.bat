@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Setting up Python environment for Auralis on Windows...
    where uv >nul 2>nul
    if %errorlevel%==0 (
        uv sync
    ) else (
        python -m venv .venv
        .venv\Scripts\python.exe -m pip install --upgrade pip
        .venv\Scripts\python.exe -m pip install regex torch
    )
)

.venv\Scripts\python.exe app.py %*
endlocal
