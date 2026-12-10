#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "=== Lookpress ==="

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed. Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ ! -f .env ]; then
  cp .env.example .env
  echo ""
  echo "Created .env from .env.example."
  echo "You can add your FAL_KEY or OPENROUTER_API_KEY inside .env at any time."
  echo "(Local tools like Gang Sheet work right away without API keys.)"
  echo ""
fi

echo "Syncing dependencies..."
uv sync

echo "Starting Lookpress at http://127.0.0.1:7860 ..."
(sleep 3 && open "http://127.0.0.1:7860" >/dev/null 2>&1) &
exec uv run lookpress
