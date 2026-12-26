#!/usr/bin/env bash
# macOS / Linux equivalent of run.bat
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
PY=.venv/bin/python
"$PY" -m pip install -q -r requirements.txt
# Download the local model the first time (skipped when an Ollama Cloud key is set).
if command -v ollama >/dev/null; then
  "$PY" -c "import config as c, subprocess as s; c.OLLAMA_API_KEY or s.call(['ollama','show',c.OLLAMA_MODEL], stdout=s.DEVNULL, stderr=s.DEVNULL) == 0 or s.call(['ollama','pull',c.OLLAMA_MODEL])"
fi
"$PY" -m streamlit run app.py --server.address 127.0.0.1
