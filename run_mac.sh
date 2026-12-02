#!/bin/bash
# Mac launcher: creates a local virtualenv, installs dependencies, starts the web UI.
set -e
cd "$(dirname "$0")"
PY=$(command -v python3.11 || command -v python3.10 || command -v python3.12 || command -v python3)
echo "Using $PY ($($PY --version))"
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
export PYTHONWARNINGS="ignore::UserWarning:streamlit"
streamlit run ./webui/Main.py --browser.gatherUsageStats=False
