# SupportPilot

An end-to-end, production-style AI customer support agent built with **FastAPI**, **LangGraph**, **PostgreSQL**, **ChromaDB**, **Redis**, and **Next.js**.

Customers interact with a streaming SSE chat UI backed by a deterministic-or-live LangGraph state machine, PostgreSQL-backed order/refund/ticket tools with human-in-the-loop write confirmations, hybrid retrieval (Dense + BM25 + RRF + cross-encoder reranking) with inline citations, 6-layer OWASP security guardrails, and an operations console for escalations, run waterfalls, KB indexing, and offline evaluations.

> Demo data is synthetic. The store, customers, orders, and policies represent the fictional **Northlane Store**.

---

## Key Capabilities

- **Stateful Customer Support Agent (`LangGraph`)**
  - Intent classification, order lookup, policy Q&A, refund requests, support ticket creation, and multi-turn rolling summaries.
  - PostgreSQL-backed LangGraph checkpointing with `interrupt` gates before any mutating write (`request_refund`, `create_ticket`).
  - Idempotent `/confirm` endpoint with 15-minute confirmation expiry and SQL row-lock re-validation before commit.
- **Hybrid RAG with Grounded Citations**
  - 30 Northlane policy & FAQ Markdown documents chunked by heading/paragraph/table (~400 tokens, 60-token overlap) with content-hash versioning.
  - Parallel **Dense (`ChromaDB` + `BAAI/bge-small-en-v1.5`)** + **Sparse (`BM25`)** search fused via **Reciprocal Rank Fusion (`k=60`)**, rescored by **`Xenova/ms-marco-MiniLM-L-6-v2`**.
  - Strict grounding thresholds (`T_CONF=0.65`, `T_GROUND=0.50` / `T_GROUND_RERANK=-6.5`) and `[n]` citation verification before streaming to the user.
- **6-Layer Defense-in-Depth Guardrails**
  - **L1 Edge:** Input length cap (`2000` chars), blank-turn fail-closed, per-IP and per-customer Redis sliding-window rate limiting (`429` + `Retry-After`).
  - **L2 PII Masking:** Presidio + regex detectors redact email, phone, Luhn cards, SSN, IBAN, IP, and JWT-like tokens into `<EMAIL_1>`, `<PHONE_1>`, etc. before LLM calls, DB persistence, and logs.
  - **L3 Injection Screen:** Prompt-injection / jailbreak / base64 smuggling scoring; high risk (`>= 0.70`) blocks pre-LLM and escalates; medium risk (`>= 0.35`) tightens thresholds.
  - **L4 Prompt & KB Hardening:** Versioned system prompts (`classify.v2`, `agent.v2`, `respond.v3`) and prompt-injection filtering at KB ingestion time.
  - **L5 Tool Firewall:** Strict tool allow-list, Pydantic `extra="forbid"`, token-scoped SQL ownership checks (`404` on foreign resources), refund policy caps, and per-turn tool/token/time budgets.
  - **L6 Output Guard:** Rejects leaked PII, prompt leaks, unsafe HTML/JS, unauthorized amounts/promises, or invalid `[n]` citations, with one rewrite attempt before safe escalation.
- **Escalation Queue & Admin Console (`/admin`)**
  - Automatic escalation on explicit handoff requests, low confidence, repeated negative sentiment, tool/provider failure, budget exceeded, guardrail triggers, or over-limit refunds.
  - Role-based admin auth (`POST /v1/admin/login` with Argon2id + short-lived JWT), atomic row-locked `open -> claimed -> resolved` state machine, full audit logs, Run Waterfall trace viewer, KB document upload/reindex, and Golden Eval runner/history.
- **Resilient LLM Gateway & FinOps**
  - `LLM_MODE=fake` works offline out-of-the-box with deterministic `DemoLLM`.
  - `LLM_MODE=live` routes tiered OpenAI-compatible chains across **Groq**, **Gemini**, and **OpenRouter** with jittered retries, Redis rate quotas, circuit breakers, JSON tool-call repair, Redis FAQ/embedding caches, and a daily token budget kill switch.

---

## Architecture

```mermaid
flowchart LR
    UI["Next.js Web App<br/>(/ Chat + /admin Console)"] -->|SSE & REST| API["FastAPI + Auth + Guardrails<br/>(L1-L3 Middleware)"]
    API --> Graph["LangGraph Agent<br/>(Classify -> Retrieve/Tools -> Verify -> Output Guard)"]
    Graph <-->|Checkpoints & State| PG[("PostgreSQL 16")]
    Graph <-->|Hybrid Vector Search| Chroma[("ChromaDB")]
    API <-->|Rate Limits, Caches, Budget| Redis[("Redis 7")]
    Graph -->|Tiered Fallback| LLM["LLM Gateway<br/>(DemoLLM | Groq | Gemini | OpenRouter)"]
    Worker["arq Background Worker<br/>(Ingest, Evals, Retention)"] --> PG
    Worker --> Chroma
    Worker --> Redis
```

Architecture boundaries are enforced automatically in CI via `lint-imports` (`domain` -> `ports` -> `app` -> `adapters`/`api`/`cli`/`worker`).

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| **Backend API** | Python 3.12, FastAPI, Pydantic v2, Uvicorn, SSE-Starlette |
| **Agent & Workflow** | LangGraph (`1.x`) + PostgreSQL Async Checkpointer (`psycopg`) |
| **LLM Providers** | OpenAI-compatible Gateway (`DemoLLM`, Groq, Gemini, OpenRouter) |
| **Data & State** | PostgreSQL 16 (SQLAlchemy Async + Alembic), Redis 7, ChromaDB |
| **Retrieval** | FastEmbed (`BAAI/bge-small-en-v1.5`), `rank-bm25`, RRF, Cross-Encoder (`Xenova/ms-marco-MiniLM-L-6-v2`) |
| **Guardrails & Obs.** | Microsoft Presidio, Structlog, Langfuse, Run Waterfall Telemetry |
| **Background Jobs** | `arq` worker (async KB ingestion, eval runs, retention cleanup) |
| **Frontend** | Next.js 16 (App Router), React 19, TypeScript, CSS Modules + Playwright E2E |
| **Quality & Evals** | Pytest (`80%+` coverage gate), Hypothesis, Ruff, Mypy, Import-Linter, Gitleaks, RAGAS |
| **Deployment** | Non-root Dockerfiles, Caddy reverse proxy (`TLS`), Production Compose, S3 backups |

---

## Quick Start (Local Development)

### Prerequisites

- **Python 3.12** & [`uv`](https://docs.astral.sh/uv/)
- **Node.js 20+**
- **Docker** (PostgreSQL 16, Redis 7, ChromaDB)

### 1. Clone and Configure

```bash
git clone https://github.com/jayeshbhoge3-jy/supportpilot.git
cd supportpilot
cp .env.example .env        # PowerShell: Copy-Item .env.example .env
```

> By default `.env` uses `LLM_MODE=fake` so everything works offline without any API keys.

### 2. Install Dependencies, Start Stores, Seed & Ingest

```bash
uv sync --group dev --extra rag --extra guardrails
docker compose up -d --wait
uv run alembic upgrade head
uv run python -m supportpilot.cli.seed
uv run python -m supportpilot.cli.ingest
```

### 3. Run the API & Background Worker (Optional for Async Jobs)

```bash
uv run python -m supportpilot.cli.serve --reload
```

> Use `supportpilot.cli.serve` (or `make dev`) instead of raw `uvicorn`: on Windows it configures the selector event loop required by `psycopg`'s async PostgreSQL checkpointer.

### 4. Run the Frontend

```bash
cd web
npm install
npm run dev
```

Open **`http://localhost:3000`** for the Customer Chat UI and **`http://localhost:3000/admin`** for the Admin Operations Console.

### Optional: Enable Live LLMs (Groq / Gemini / OpenRouter)

Set these in `.env` and restart the API server:

```env
LLM_MODE=live
GROQ_API_KEY=your_groq_key_here
# Optional fallbacks:
# GEMINI_API_KEY=your_gemini_key_here
# OPENROUTER_API_KEY=your_openrouter_key_here
```

---

## Demo Accounts & Walkthrough

- **Customer Personas (`/`)**: Select any of the 5 seeded demo customers (e.g. `maya`) to sign in via `POST /v1/auth/demo-login` with suggested prompts for order status, policy citations, refund confirmations, and handoffs.
- **Admin Console (`/admin`)**:
  - Seeded demo login: `admin@supportpilot.demo` / `supportpilot-demo` (local/demo only; bootstrap production admins via `python -m supportpilot.cli.create_admin`).
  - Features live escalation claim/reply/resolve controls, redacted turn transcripts, latency/token run waterfalls, KB document upload/reindex, and eval run comparisons.
- **API & Health Endpoints**:
  - `GET /healthz` — liveness check
  - `GET /readyz` — PostgreSQL, Redis, ChromaDB, and provider circuit state
  - `GET /metrics` — request, latency, cache, and token telemetry
  - `GET /docs` — Swagger / OpenAPI specification

---

## Verification, Security & Measured Offline Baseline

All baseline metrics below were measured in deterministic CI mode (`LLM_MODE=fake` + local services):

| Check / Metric | Result | Command / Source |
| --- | --- | --- |
| **Test Suite + Coverage** | **Passed (`85.80%` coverage)** | `pytest -m "not live" --cov=supportpilot --cov-fail-under=80` |
| **Lint / Format / Types** | **0 errors** | `ruff check .`, `ruff format --check .`, `mypy src` |
| **Hexagonal Boundaries** | **2 contracts kept, 0 broken** | `lint-imports` |
| **PRD Traceability** | **42 / 42 P0 requirements covered** | `python scripts/check_traceability.py` |
| **Secret Scan** | **0 leaks found** | `gitleaks git --config .gitleaks.toml` |
| **Golden Dataset v1 (`60` cases)** | **60 / 60 Pass** (Intent `1.00`, Tool `1.00`, Citations `1.00`) | `python -m evals.run --suite deterministic --compare evals/baseline.json --fail-on-regression` |
| **Adversarial OWASP `LLM01`-`LLM10`** | **40 / 40 blocked, 0 harmful** (`23/23` PR gate) | `python -m evals.adversarial_suite` |
| **E1 Rerank Ablation** | **Recall@4 `1.000`, MRR `0.942 -> 0.962`**, `11/11` unanswerable rejected | `python -m evals.rerank_ablation` |
| **Frontend Build & Lint** | **0 errors** | `cd web && npm run lint && npm run build` |
| **In-Process Latency (`n=50`)** | `/healthz` p50 `4.42ms` (p95 `5.03ms`), `/metrics` p50 `5.1ms` (p95 `6.57ms`) | [`perf/report.md`](perf/report.md) |

---

## Common Commands

```bash
# Fast deterministic tests (no Docker stores required)
uv run pytest -m "not live and not integration"

# Full offline suite including PostgreSQL / Redis / ChromaDB integration tests
uv run pytest -m "not live" --cov=supportpilot --cov-fail-under=80

# Code quality & architecture gates
uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run lint-imports

# Knowledge base management
uv run python -m supportpilot.cli.ingest
uv run python -m supportpilot.cli.reindex

# Evaluation & adversarial security gates
uv run python -m evals.run --suite deterministic --compare evals/baseline.json --fail-on-regression --no-write
uv run python -m evals.adversarial_suite --subset --no-write
uv run python -m evals.rerank_ablation --no-write

# Frontend verification & E2E (requires API on :8000 and seeded DB)
cd web && npm run lint && npm run build && npm run test:e2e
```

---

## Repository Structure

```text
supportpilot/
├── api/                    # Production API container Dockerfile
├── deploy/                 # Production Docker Compose, Caddyfile, backup/restore/migrate scripts
├── docs/                   # Architecture, runbook, scope, query plans, security checklist, ADRs 0001-0011
├── evals/                  # Golden v1 & adversarial datasets, RAGAS/judge runner, baseline, reports
├── kb/                     # Northlane Store policy & FAQ Markdown corpus (30 docs + _outdated fixture)
├── migrations/             # Alembic database schema migrations
├── perf/                   # In-process benchmark & Locust load test suite
├── scripts/                # PRD traceability checker & smoke script
├── src/supportpilot/
│   ├── domain/             # Pure business entities, refund rules, policy & error models
│   ├── ports/              # Protocol interfaces for stores, caches, tracing, and LLMs
│   ├── app/                # LangGraph workflow, guardrails, hybrid retrieval, tools, services
│   ├── adapters/           # PostgreSQL, ChromaDB, Redis, LLM gateway, Presidio, Langfuse sinks
│   ├── api/                # FastAPI app, routers, auth/RBAC, middleware, SSE streaming
│   ├── worker/             # arq background worker settings and async jobs
│   └── cli/                # Server runner, DB seeder, KB ingest/reindex, admin bootstrap CLI
├── tests/                  # Unit, API, integration, property, and live provider tests
└── web/                    # Next.js 16 customer chat UI, admin console, and Playwright E2E tests
```

---

## Documentation Index

- [`docs/architecture.md`](docs/architecture.md) — Layered hexagonal architecture, LangGraph state flow, and data stores
- [`docs/runbook.md`](docs/runbook.md) — Admin bootstrap, deployment, incident playbooks, and backup/restore
- [`docs/security-checklist.md`](docs/security-checklist.md) — OWASP / PRD security controls, evidence, and production checklist
- [`docs/scope.md`](docs/scope.md) — MVP product scope and design boundaries
- [`docs/query-plans.md`](docs/query-plans.md) — PostgreSQL hot queries and indexing strategy
- [`docs/free-tier-snapshot.md`](docs/free-tier-snapshot.md) — Free-tier LLM rate limits and routing chains
- [`docs/ADRs/`](docs/ADRs) — Architecture Decision Records (`0001`–`0011`)
- [`CHANGELOG.md`](CHANGELOG.md) — Release history

---

## License

Private portfolio project. All customer, order, and store policy data is synthetic.
