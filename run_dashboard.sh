#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "============================================================================"
echo "  Idle Land Mapper 6.0 - All-Thailand Environmental Research Platform"
echo "============================================================================"

if [ ! -d ".venv" ]; then
    echo "[1/3] Creating virtual environment (.venv)..."
    python3 -m venv .venv
fi

if [ ! -x ".venv/bin/streamlit" ]; then
    echo "[2/3] Installing required packages from requirements.txt..."
    .venv/bin/python -m pip install --upgrade pip >/dev/null
    .venv/bin/python -m pip install -r requirements.txt
fi

echo "[3/3] Launching Idle Land Mapper 6.0 Dashboard..."
.venv/bin/streamlit run app.py
