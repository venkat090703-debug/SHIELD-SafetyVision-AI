#!/usr/bin/env bash
# Linux / macOS helper: set up, test and start API + dashboard.
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/pip install -r requirements-dev.txt
fi
.venv/bin/python -m ruff check .
.venv/bin/python -m pytest -q
.venv/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000 &
API_PID=$!
trap 'kill $API_PID' EXIT
.venv/bin/streamlit run app.py --server.port 8501
