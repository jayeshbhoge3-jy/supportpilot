.PHONY: help dev-setup dev web test test-all lint format migrate seed ingest reindex worker eval eval-smoke-golden eval-compare traceability eval-ablation eval-smoke eval-adversarial eval-adversarial-subset

help:
	@echo "make dev-setup  install deps, start stores, migrate"
	@echo "make dev        run the API with reload"
	@echo "make web        run the Next.js demo chat on :3000"
	@echo "make test       fast deterministic tests"
	@echo "make lint       ruff + mypy + import-linter"
	@echo "make migrate    alembic upgrade head"
	@echo "make seed       seed demo customers, orders, policy rules and admin"
	@echo "make ingest     ingest kb/ into PostgreSQL + ChromaDB"
	@echo "make reindex    rebuild the Chroma collection from PostgreSQL chunks"
	@echo "make eval-ablation  run the E1 rerank ablation (needs migrated, seeded, ingested stores)"
	@echo "make eval-smoke     fast smoke test of the ablation harness"
	@echo "make eval-adversarial         run the 40-case OWASP-mapped adversarial suite and write evals/reports/adversarial.md"
	@echo "make eval-adversarial-subset  run the deterministic 23-case PR subset without writing reports"
	@echo "make eval                     run full golden evaluation suite"
	@echo "make eval-smoke-golden        run deterministic 60-case golden regression gate"
	@echo "make eval-compare             compare evals/baseline.json vs latest report"
	@echo "make traceability             check every P0 requirement has a @pytest.mark.req test"

dev-setup:
	uv sync --group dev --extra rag --extra guardrails
	docker compose up -d --wait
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

eval-ablation:
	uv run python -m evals.rerank_ablation

eval-smoke:
	uv run pytest tests/unit/test_ablation.py -q

eval-adversarial:
	uv run python -m evals.adversarial_suite

eval-adversarial-subset:
	uv run python -m evals.adversarial_suite --subset --no-write

eval:
	uv run python -m evals.run --suite full --cache .eval-cache --throttle

eval-smoke-golden:
	uv run python -m evals.run --suite deterministic --compare evals/baseline.json --fail-on-regression

eval-compare:
	uv run python -m evals.compare evals/baseline.json evals/reports/golden_deterministic.json

traceability:
	uv run python scripts/check_traceability.py
