#!/usr/bin/env bash
# Creates scripts/.venv (Python 3.12 via uv) if missing, installs packages, runs python_check.py.
# xgboost 3.4.2 has no PyPI release; 3.4.1 is the nearest.
set -euo pipefail
cd "$(dirname "$0")"
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
if [ ! -x .venv/bin/python ]; then
  "$UV" venv --python 3.12 .venv
fi
"$UV" pip install --python .venv/bin/python -q xgboost==3.4.1 lightgbm==4.7.0 numpy pandas
.venv/bin/python python_check.py
.venv/bin/python python_projects.py
