#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3.11}"

"$PYTHON_BIN" -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip==25.3
python -m pip install -r environment/requirements-frozen.txt

echo ""
echo "Environment created successfully."
python --version
python -m pip --version
