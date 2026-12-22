#!/bin/sh
# Builds a Python 3.10 environment in .venv, installs requirements.txt and runs evaluate.py.
# Extra arguments go to evaluate.py, for example:  sh setup_and_evaluate.sh --model small
#
# evogym 2.0.0 is not published for Python 3.11 or later, so Python 3.10 is required.
# To use a different interpreter:  PYTHON=/path/to/python3.10 sh setup_and_evaluate.sh
set -e
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3.10}"
if [ ! -d .venv ]; then
  "$PYTHON" -m venv .venv
fi
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python evaluate.py "$@"
