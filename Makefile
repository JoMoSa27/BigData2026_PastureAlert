# Shortcuts. Run "make help" to see them.
.PHONY: help setup test lint check check-live serve

help:
	@echo "make setup       create .venv and install everything"
	@echo "make test        run the unit and impact tests"
	@echo "make lint        check code style with ruff"
	@echo "make check       phase checks without internet"
	@echo "make check-live  phase checks calling the real APIs"
	@echo "make serve       interface + chat on http://localhost:8000"

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

test:
	.venv/bin/python -m pytest

lint:
	.venv/bin/ruff check .

check:
	.venv/bin/python scripts/check_phases.py

check-live:
	.venv/bin/python scripts/check_phases.py --live

serve:
	.venv/bin/python scripts/serve.py
