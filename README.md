# SupportPilot

A production-style AI customer support agent. A Next.js chat streams over SSE from a
FastAPI service running a LangGraph state machine; tools are deterministic
PostgreSQL-backed functions; policy answers come from hybrid retrieval (BM25 + dense
vectors + reranking) with citations; guardrails, traces and an evaluation gate run in CI.

> Demo data is synthetic. The shop, customers and policies are fictional ("Northlane Store").

## Status

Built phase by phase from `SupportPilot PRD, Architecture and Build Guide v1.0`.
Current phase: **Phase 0 — foundations** (skeleton, settings, health, CI, stores).

## Stack

| Layer | Technology |
| --- | --- |
| API | Python 3.12, FastAPI, Pydantic v2, uvicorn |
| Agent | LangGraph with PostgreSQL checkpointer |
| LLM access | OpenAI-compatible SDK against free-tier providers (Groq, Gemini, OpenRouter) |
| Data | PostgreSQL 16, ChromaDB, Redis 7 |
| Retrieval | FastEmbed (bge-small-en-v1.5) + BM25 + RRF + cross-encoder reranker |
| Evaluation | RAGAS, LLM judge, pytest, GitHub Actions |
| Frontend | Next.js (App Router), TypeScript, Tailwind |
| Deploy | Docker Compose, Caddy, AWS EC2, Neon, Vercel |

## Run locally

Prerequisites: Python 3.12, [uv](https://docs.astral.sh/uv/), Node 20+, Docker.

```bash
cp .env.example .env
uv sync --group dev
docker compose up -d
uv run alembic upgrade head
uv run python -m supportpilot.cli.seed
uv run uvicorn supportpilot.api.main:app --reload
```

Windows (PowerShell) equivalents:

```powershell
Copy-Item .env.example .env
uv sync --group dev
docker compose up -d
uv run alembic upgrade head
uv run python -m supportpilot.cli.seed
uv run uvicorn supportpilot.api.main:app --reload
```

The API starts in `LLM_MODE=fake`, so no provider keys are needed for development and
tests. Check:

- `GET /healthz` — process is up
- `GET /readyz` — PostgreSQL, Redis and ChromaDB reachable
- `GET /docs` — OpenAPI UI

## Tests

```bash
uv run pytest                      # deterministic suite
uv run pytest -m integration       # needs docker compose up
uv run ruff check . && uv run mypy src && uv run lint-imports
```

## Repository layout

```
src/supportpilot/
  domain/      pure business rules (refund engine, policy, errors)
  ports/       Protocol interfaces
  app/         agent graph, guardrails, retrieval, tools, services
  adapters/    PostgreSQL, ChromaDB, Redis, LLM providers, tracing
  api/         FastAPI routers, auth, middleware, SSE
  worker/      arq jobs (ingest, eval, retention)
  cli/         seed, ingest, admin creation
web/           Next.js chat and admin console
evals/         golden and adversarial datasets, harness, baselines
kb/            Northlane Store policy and FAQ documents
docs/          ADRs, runbook, free-tier snapshot
```

## Documentation

- `docs/free-tier-snapshot.md` — free-tier limits to verify before each launch
- `docs/ADRs/` — architecture decision records
- PRD: `SupportPilot PRD, Architecture and Build Guide v1.0` (kept outside the repo)

## Licence

Private portfolio project. No real company data is used.
