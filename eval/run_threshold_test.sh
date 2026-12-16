#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if ! curl -sf http://localhost:11434/api/tags >/dev/null; then
    echo "Ollama läuft nicht. Bitte zuerst starten." >&2
    exit 1
fi

export OLLAMA_VERSION="$(ollama --version 2>/dev/null | tail -n1 || echo unknown)"
uv run python eval/threshold_test.py "$@"
