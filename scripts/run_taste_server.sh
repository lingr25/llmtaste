#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export LLMTASTE_HOST="${LLMTASTE_HOST:-127.0.0.1}"
export LLMTASTE_PORT="${LLMTASTE_PORT:-18766}"
export LLMTASTE_IDLE_UNLOAD_SEC="${LLMTASTE_IDLE_UNLOAD_SEC:-600}"
export PYTORCH_ENABLE_MPS_FALLBACK=1

exec "$ROOT_DIR/.venv/bin/python" -m llmtaste.server
