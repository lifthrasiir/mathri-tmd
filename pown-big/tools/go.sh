#!/bin/sh
# The edge checks, then the production run (stops at the first failure).
set -e
cd "$(dirname "$0")/.."
SKIP_WRAP=1 tools/val.sh build/val
[ -f data/plan.txt ] || ../.venv/Scripts/python tools/run.py plan
../.venv/Scripts/python -u tools/run.py local
