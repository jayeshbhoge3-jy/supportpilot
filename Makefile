.PHONY: help dev-setup dev web test test-all lint format migrate seed ingest reindex worker eval-smoke

help:
	@echo "make dev-setup  install deps, start stores, migrate"
	@echo "make dev        run the API with reload"
	@echo "make web        run the Next.js demo chat on :3000"
	@echo "make test       fast deterministic tests"
	@echo "make lint       ruff + mypy + import-linter"
	@echo "make migrate    alembic upgrade head"
	@echo "make seed       seed demo customers, orders and policy rules"
	@echo "make ingest     ingest kb/ into PostgreSQL + ChromaDB"
	@echo "make reindex    rebuild the Chroma collection from PostgreSQL chunks"

dev-setup:
	uv sync --group dev --extra rag
	docker compose up -d
	uv run alembic upgrade head
	uv run python -m supportpilot.cli.seed
	uv run python -m supportpilot.cli.ingest

dev:
	uv run python -m supportpilot.cli.serve --reload --port 8000

web:
	cd web && npm run dev

worker:
	uv run arq supportpilot.worker.settings.WorkerSettings

test:
	uv run pytest -m "not live and not integration"

test-all:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src
	uv run lint-imports

format:
	uv run ruff check --fix .
	uv run ruff format .

migrate:
	uv run alembic upgrade head

seed:
	uv run python -m supportpilot.cli.seed

ingest:
	uv run python -m supportpilot.cli.ingest

reindex:
	uv run python -m supportpilot.cli.reindex

eval-smoke:
	uv run python -m evals.run --suite deterministic
	uv run python -m evals.run --suite smoke --compare evals/baseline.json
