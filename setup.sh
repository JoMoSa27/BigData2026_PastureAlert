#!/usr/bin/env bash
# Local setup for PastureAlert.
#   1. creates .venv and installs the dependencies
#   2. runs style checks, tests and the offline phase checks
#   3. runs the live phase checks (needs internet)
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
ruff check .
python -m pytest
python scripts/check_phases.py
echo "--- Live checks (real APIs) ---"
python scripts/check_phases.py --live
