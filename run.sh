#!/usr/bin/env bash
# macOS / Linux equivalent of run.bat
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
PY=.venv/bin/python
"$PY" -m pip install -q -r requirements.txt
"$PY" -m streamlit run app.py --server.address 127.0.0.1
