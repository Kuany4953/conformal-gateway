.PHONY: install check test lint audit types bench serve up down

install:
	uv venv --python 3.13 && uv pip install -e . --group dev

lint:
	.venv/bin/ruff check .

audit:
	.venv/bin/pip-audit --skip-editable --desc

types:
	.venv/bin/mypy

test:
	.venv/bin/pytest --cov-fail-under=100

bench:
	PYTHONPATH=src .venv/bin/python bench/run_benchmark.py --tasks 4000

check: lint audit types test bench

serve:
	PYTHONPATH=src .venv/bin/uvicorn gateway.server:app --reload --port 8080

up:
	docker compose up --build

down:
	docker compose down -v
