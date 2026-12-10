@echo off
setlocal
cd /d "%~dp0"

echo === Lookpress ===

where uv >nul 2>nul
if errorlevel 1 (
    echo uv is not installed. Please install uv from https://docs.astral.sh/uv/getting-started/installation/
    pause
    exit /b 1
)

if not exist .env (
    copy .env.example .env >nul
    echo.
    echo Created .env from .env.example.
    echo Add FAL_KEY or OPENROUTER_API_KEY in .env to enable AI features.
    echo Local tools like Gang Sheet work right away without API keys.
    echo.
)

echo Syncing dependencies...
uv sync

echo Starting Lookpress at http://127.0.0.1:7860 ...
start "" "http://127.0.0.1:7860"
uv run lookpress
