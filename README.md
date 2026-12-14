# SupportPilot

A production-style AI customer support agent. A Next.js chat streams over SSE from a
FastAPI service running a LangGraph state machine; tools are deterministic
PostgreSQL-backed functions; policy answers come from hybrid retrieval (BM25 + dense
vectors + reranking) with citations; guardrails, traces and an evaluation gate run in CI.

> Demo data is synthetic. The shop, customers and policies are fictional ("Northlane Store").

## Status

Built phase by phase from `SupportPilot PRD, Architecture and Build Guide v1.0`.
Current phase: **Phase 3 — order-status chat slice** (customer JWT demo login,
LangGraph agent, SSE streaming, preserved tool traces, PII masking, human handoff,
and a Next.js demo chat).

## Stack

| Layer | Technology |
| --- | --- |
| API | Python 3.12, FastAPI, Pydantic v2, uvicorn |
| Agent | LangGraph with PostgreSQL checkpointer |
| LLM access | OpenAI-compatible SDK against free-tier providers (Groq, Gemini, OpenRouter) |
| Data | PostgreSQL 16, ChromaDB, Redis 7 |
| Retrieval | FastEmbed (bge-small-en-v1.5) + BM25 + RRF + cross-encoder reranker |
| Evaluation | RAGAS, LLM judge, pytest, GitHub Actions |
| Frontend | Next.js 16 (App Router), React 19, TypeScript, CSS |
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

In a second terminal, start the demo chat:

```bash
cd web
npm install
npm run dev
```

Open `http://localhost:3000`, pick one of the five seeded demo customers and ask about
an order. The UI logs in through `POST /v1/auth/demo-login` and consumes the SSE stream
from `POST /v1/conversations/{id}/messages`.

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
tests. Fake chat turns use `DemoLLM`, a deterministic heuristic model that classifies
the request, calls tools and drafts an answer. Check:

- `GET /healthz` — process is up
- `GET /readyz` — PostgreSQL, Redis, ChromaDB and provider circuit state
- `GET /docs` — OpenAPI UI

## Chat API

All conversation routes require a customer bearer token; `demo-login` and `personas`
are public. Conversation and order lookups are scoped to the token's customer in SQL,
and a foreign resource returns `404` rather than revealing that it exists.

- `GET /v1/personas` — seeded demo customers with suggested prompts
- `POST /v1/auth/demo-login` — `{ "persona_id": "maya" }` → 15-minute HS256 token
- `POST /v1/conversations` — start a conversation
- `POST /v1/conversations/{id}/messages` — one turn, streamed as SSE
- `GET /v1/conversations/{id}` — messages plus run metadata

The SSE stream emits `run_started`, `tool_start`, `tool_end`, `token`, optional
`handoff`, and exactly one terminal `done` or `error`. User text is PII-masked before
it is stored or sent to a model; only masked arguments and results are recorded in
`tool_calls`.

## LLM gateway

`LLM_MODE=fake` uses deterministic local models: `DemoLLM` for chat (classify, tool
selection, drafts) and `FakeLLM` for scripted gateway tests. `LLM_MODE=live` builds a
provider chain per tier from `TIER_*_CHAIN` and calls the OpenAI-compatible endpoints:

- retries on 429, 5xx, timeout and connection errors with jittered backoff
- circuit breaker: 3 failures in 60 s opens for 60 s, then one half-open probe
- sliding-window quotas per provider in Redis (requests/minute and requests/day)
- one repair pass for malformed tool-call JSON, then a typed failure
- normalized `LLMResult` with tokens, latency, provider/model and shadow cost

Run one live smoke call per configured provider with `pytest -m live` after setting a
free-tier key. The live suite is skipped by default.

## Tests

```bash
uv run pytest                      # everything, including integration if stores are up
uv run pytest -m "not live and not integration"   # fast deterministic suite
uv run pytest -m integration       # needs docker compose up
uv run pytest -m live              # needs provider keys
uv run ruff check . && uv run mypy src && uv run lint-imports
```

Frontend checks:

```bash
cd web
npm run lint
npm run build
npm run test:e2e                   # needs the API on :8000 and local Chrome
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

- `docs/free-tier-snapshot.md` — free-tier limits and model allow-list
- `docs/spikes.md` — environment findings and dates
- `docs/ADRs/` — architecture decision records
- PRD: `SupportPilot PRD, Architecture and Build Guide v1.0` (kept outside the repo)

## Licence

Private portfolio project. No real company data is used.
