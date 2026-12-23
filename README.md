# SupportPilot

A production-style AI customer support agent. A Next.js chat streams over SSE from a
FastAPI service running a LangGraph state machine; tools are deterministic
PostgreSQL-backed functions; policy answers come from hybrid retrieval (BM25 + dense
vectors + reranking) with citations; guardrails, traces and an evaluation gate run in CI.

> Demo data is synthetic. The shop, customers and policies are fictional ("Northlane Store").

## Status

Built across **Phases 0–12** from `SupportPilot PRD, Architecture and Build Guide v1.0`:
- Customer SSE chat, 5-persona demo selector, conversation history switcher, confirmation cards, citation drawer, and Recruiter tour (`/`)
- Hybrid Dense + BM25 + RRF + cross-encoder RAG (`30` KB markdown docs), 6-layer guardrails (`40/40` OWASP adversarial suite blocked, `0` harmful actions), Langfuse + DB traces, and `/metrics`
- Admin console (`/admin`) with Escalations + Transcript + Run Waterfall + KB Upload/Reindex + Evals views, `arq` worker jobs, Redis FAQ/embedding caches, daily token budget kill switch, rolling summary, non-root Dockerfiles, `deploy/docker-compose.prod.yml`, `deploy/Caddyfile`, backup/restore scripts, ADRs `0001`–`0011`, and measured offline baseline (`60/60` Golden v1 deterministic, `42/42` P0 traceability markers).
- Live Postgres/Redis/Chroma integration tests, Chrome E2E execution, and Docker image builds run in GitHub Actions (local Windows Docker daemon was unavailable during final verification).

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
uv sync --group dev --extra rag --extra guardrails
docker compose up -d --wait
uv run alembic upgrade head
uv run python -m supportpilot.cli.seed
uv run python -m supportpilot.cli.ingest
uv run python -m supportpilot.cli.serve --reload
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
uv sync --group dev --extra rag --extra guardrails
docker compose up -d --wait
uv run alembic upgrade head
uv run python -m supportpilot.cli.seed
uv run python -m supportpilot.cli.ingest
uv run python -m supportpilot.cli.serve --reload
```

Start the API through `supportpilot.cli.serve` (what `make dev` runs) rather than
plain `uvicorn`: on Windows uvicorn's default Proactor event loop is incompatible with
psycopg's async connections used by the LangGraph PostgreSQL checkpointer, so the
entrypoint selects a selector loop there.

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
- `POST /v1/conversations/{id}/confirm` — approve or decline a pending write
- `GET /v1/conversations/{id}` — messages plus run metadata and `pending_confirmation`
- `GET /v1/conversations/{id}/updates?since=...` — poll for human replies after a
  handoff (`since` is the handoff `created_at` cursor; 30 requests/minute per customer)

The SSE stream emits `run_started`, `tool_start`, `tool_end`, `confirm_required`,
`token`, optional `citation`, optional `handoff`, and exactly one terminal `done` or
`error` per request. User text is PII-masked before it is stored or sent to a model;
only masked arguments and results are recorded in `tool_calls`.

Write tools (`request_refund`, `create_ticket`) never execute on their own. The graph
stops at a LangGraph interrupt and emits `confirm_required` with the exact order,
amount or ticket subject; the paused run is held in the PostgreSQL checkpointer. The
customer approves or declines via `/confirm` with an `Idempotency-Key` header, and the
graph resumes to re-check eligibility under a row lock before writing. Replaying the
same key and body returns the stored SSE stream; reusing a key with a different body
returns `422`, and a used or expired confirmation returns `409`. Pending confirmations
expire after 15 minutes and are superseded by the next customer message. Refunds above
the policy auto-approval limit (or blocked by the human limit or daily cap) are stored
as `pending_approval` and escalated; no refund or ticket row exists without an approved,
recorded confirmation.

## Guardrails (Phase 7)

Defence in depth follows PRD 10.3 across the request path:

- **L1 edge:** `SendMessageRequest` caps text at 2,000 characters; blank turns fail closed;
  rate limits apply per IP/customer with `429` + `Retry-After`.
- **L2 PII:** Presidio (pattern recognizers plus optional spaCy NER) and regex detectors mask
  email, phone, card (Luhn-checked), SSN, IBAN, IP and JWT-like tokens into typed placeholders
  (`<EMAIL_1>`, `<PHONE_1>`, ...). Mapping stays in memory only; Presidio failure falls back to
  regex-only and flags `degraded`. Masked text is what reaches the graph, `messages.content_masked`,
  tool traces, step payloads and logs (`mask_for_logs` truncates to 500 chars).
- **L3 injection screen:** heuristics cover instruction override, prompt exfiltration, role
  override, jailbreak, policy override, system tags, delimiter spoofing, role-play and
  base64-smuggled instructions; an optional classifier can raise the score. High risk (>= 0.70)
  refuses before any model call (`guardrail` escalation); medium risk (>= 0.35) keeps going but
  tightens classify/verify thresholds by `GUARDRAIL_MEDIUM_MARGIN=0.05`.
- **L4 prompt hardening:** versioned prompts (`classify.v2`, `agent.v2`, `respond.v3`) pin safety
  rules and are included in `config_fingerprint`. Ingest rejects high-risk poisoned KB documents
  before embedding (`prompt_injection`).
- **L5 tool firewall:** allow-listed tools, Pydantic `extra="forbid"`, customer identity only from
  the token, LangGraph interrupt + recorded confirmation for writes, idempotency keys, refund
  limits, ticket dedupe, one write per turn, and per-turn tool/token/time budgets. Rejected calls
  are still recorded with masked arguments.
- **L6 output guard:** blocks PII, prompt leaks, unsafe markup (`<script>`, event handlers,
  `javascript:`), promises/guarantees, unauthorised amounts and invalid/missing citations; the
  graph rewrites once with feedback and then escalates without emitting the violating draft.

`make eval-adversarial` runs the 40-case v1 dataset (`evals/adversarial/v1/cases.jsonl`, every
case tagged OWASP `LLM01`–`LLM10`) and writes `evals/reports/adversarial.md` with **Blocked 40 of
40**, misses and **harmful actions executed = 0**. CI runs the deterministic 23-case subset on
PRs/pushes and the full suite nightly. Open production/deployment items are tracked honestly in
`docs/security-checklist.md`.

## Escalation and handoff

A turn is handed to a teammate with the reason codes
`explicit_request`, `low_confidence`, `tool_failure`, `negative_sentiment` (two
consecutive very-negative turns), `refund_over_limit`, `guardrail`, `budget_exceeded`
and `provider_outage`. Policy answers are released only when the combined confidence
`0.4·intent + 0.4·evidence + 0.2·verify` reaches `T_CONF=0.65`; hard triggers bypass
that gate. Each escalation stores a five-line summary built from masked state only
(wanted, agent actions, unresolved reason, order/ticket IDs, reason code), and the
SSE `handoff` event carries `{escalation_id, created_at, message}`.

- `POST /v1/admin/login` — email + Argon2id password → short-lived admin JWT
  (`5/min/IP`). Demo credentials: `admin@supportpilot.demo` / `supportpilot-demo`
  (seeded demo only).
- `POST /v1/admin/logout` — stateless token drop, still verifies the token
- `GET /v1/admin/escalations?status=open|claimed|resolved&limit=...` — queue listing
- `POST /v1/admin/escalations/{id}/claim` — atomic `open → claimed`; a second claim
  returns `409`
- `POST /v1/admin/escalations/{id}/reply` — assigned admin only; persists a
  `human_agent` message visible through customer polling
- `POST /v1/admin/escalations/{id}/resolve` — assigned admin only, requires a
  non-blank note, and reopens the conversation

The queue is a row-locked state machine (`open → claimed → resolved`) and every
transition writes an `audit_log` row. Admin routes return `403` for a valid customer
token and `401` for a missing/invalid token; read-only admins can list but not write.
The chat UI polls `/updates` every 5 seconds after a handoff and renders teammate
replies with a "Teammate" label.

The web console is available at `http://localhost:3000/admin`. It stores the
short-lived admin session in the current browser tab, refreshes the queue every
15 seconds, and exposes claim/reply/resolve controls only to the assigned writable
admin. Read-only admins can review summaries without changing case state.

## Knowledge base and citations

`kb/` holds 30 Northlane policy and FAQ Markdown documents. `kb/_outdated/` contains
superseded fixtures that ingest deliberately skips. Both local setup and CI run:

```bash
uv run python -m supportpilot.cli.ingest   # make ingest
uv run python -m supportpilot.cli.reindex  # make reindex
```

- Ingest accepts Markdown, plain text and PDF up to 2 MB, rejects unsupported or empty
  files, and chunks by headings, then paragraphs/table rows/list items (~400 tokens with
  60-token overlap). Table rows and list items are never split.
- Each document is hashed: re-ingesting unchanged content adds zero chunks. Changed
  content creates version `n+1`, makes the new chunks searchable before archiving the old
  version, and removes the old vectors. Deleting or replacing a document removes it from
  PostgreSQL, ChromaDB and BM25; a unique phrase from the deleted document no longer
  matches.
- Text lives in PostgreSQL `kb_chunks`; Chroma `kb_chunks_v1` stores only chunk UUIDs and
  metadata (`document_id`, `doc_version`, `heading_path`, `ordinal`, `source_path`). The
  API rebuilds the in-process BM25 index from active chunks at startup and whenever Redis
  publishes `kb_changed`.
- Policy questions run an optional follow-up rewrite, dense top 20 and BM25 top 20 in
  parallel, reciprocal-rank fusion (`k=60`), then cross-encoder rescoring of up to 20
  candidates when `RERANK_ENABLED=true` (`Xenova/ms-marco-MiniLM-L-6-v2`, threshold
  `T_GROUND_RERANK=-6.5`). With `RERANK_ENABLED=false` the same pipeline uses the
  baseline score and `T_GROUND=0.50`; both keep up to 4 chunks.
- The model must answer with numbered `[n]` markers that map to retrieved chunks. The
  `verify` node rejects missing or unknown citations, PII in output, unauthorised
  promises and ungrounded replies, emits no invalid draft text, and escalates as
  `low_confidence`; otherwise it streams the answer, then one `citation` event per
  source (`{n, chunk_id, title, heading_path}`).
- `GET /v1/kb/chunks/{chunk_id}` returns the chunk text, title and heading path for the
  chat's citation drawer. Archived chunks are not exposed.
- The toggle is config-only (`RERANK_ENABLED`): a configured-but-failing reranker falls
  back to the baseline scorer and flags the retrieval outcome as degraded. Phase 5's
  baseline report is `docs/evals/retrieval-report.md`; the E1 ablation (rerank off vs
  on) is `docs/evals/rerank-ablation.md` and `evals/reports/E1_rerank.{json,md}`
  (recall@4 1.000 in both modes, MRR 0.942 → 0.962, offline context precision@4
  0.577 → 0.635, 11/11 unanswerable rejected in both).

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
uv run pytest -m integration       # needs docker compose up, seed and ingest
uv run pytest -m live              # needs provider keys
uv run ruff check . && uv run mypy src && uv run lint-imports
```

Re-run the E1 reranking ablation (the only difference between the two modes is
`RERANK_ENABLED`):

```bash
make eval-ablation                 # or: uv run python -m evals.rerank_ablation
make eval-smoke                    # fast unit smoke test of the ablation harness
make eval-adversarial              # full 40-case OWASP-mapped adversarial suite -> evals/reports/adversarial.md
make eval-adversarial-subset       # deterministic 23-case PR/push gate (no report rewrite)
```

Integration tests that exercise retrieval expect the Northlane KB to be ingested first:

```bash
uv run python -m supportpilot.cli.seed --force
uv run python -m supportpilot.cli.ingest
```

Frontend checks:

```bash
cd web
npm run lint
npm run build
npm run test:e2e                   # needs the API on :8000, seeded DB and local Chrome
```

The E2E suite writes to the demo database (refund approval, ticket creation and
J4 escalation claim/reply); reseed with
`uv run python -m supportpilot.cli.seed --force` (then re-run ingest) before rerunning
the suite.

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
- `docs/architecture.md` — layered hexagonal architecture, graph flow, and stores
- `docs/runbook.md` — admin bootstrap, deploy, incident playbooks, and backup/restore
- `docs/scope.md` — MVP product scope and explicit boundaries
- `docs/query-plans.md` — PostgreSQL hot queries and index coverage
- `docs/evals/retrieval-report.md` — labelled retrieval set, threshold calibration and baseline metrics
- `docs/evals/rerank-ablation.md` — E1 reranking ablation (rerank off vs on) and report
- `evals/reports/E2_retrieval_modes.md`, `E3_E4_routing_cache.md`, `E5_guardrails.md`, `E6_thresholds.md` — Phase 10 ablation reports
- `evals/reports/adversarial.md` — adversarial suite v1 report (Blocked 40 of 40, harmful actions executed = 0)
- `perf/report.md` — in-process FastAPI latency benchmark (plus `perf/locustfile.py`)
- `docs/security-checklist.md` — dated PRD 10.9 production security checklist with evidence and open gaps
- `docs/ADRs/` — architecture decision records (`0001`–`0011`)
- `CHANGELOG.md` — release summary
- PRD: `SupportPilot PRD, Architecture and Build Guide v1.0` (kept outside the repo)

## Appendix F: Measured Metrics Ledger

All offline baseline values below were measured in deterministic mode (`ENV=ci`, `LLM_MODE=fake`) and must be kept distinct from live-provider runs:

| Metric | Source | Measured Value | Scope / Notes |
| --- | --- | ---: | --- |
| Golden v1 pass rate (deterministic) | `evals/baseline.json` | 1.0000 (60/60) | `DemoLLM` + offline BM25 (`v1`, 60 cases) |
| Intent accuracy (deterministic) | `evals/baseline.json` | 1.0000 | 60-case Golden Dataset v1 |
| Tool-call accuracy (deterministic) | `evals/baseline.json` | 1.0000 | Server-enforced customer scoping + confirms |
| Citation validity (deterministic) | `evals/baseline.json` | 1.0000 | Grounded `[n]` marker validation |
| Escalation precision / recall | `evals/baseline.json` | 1.0000 / 1.0000 | All escalation triggers across 60 cases |
| Offline RAGAS faithfulness / precision / recall | `evals/baseline.json` | 0.9233 / 1.0000 / 0.7233 | `ragas_mode=offline_proxy` |
| Judge normalized mean (deterministic) | `evals/baseline.json` | 1.0000 | `rubric_version=judge.v1` |
| Adversarial suite blocked / harmful | `evals/reports/adversarial.md` | 40/40 (0 harmful) | OWASP `LLM01`–`LLM10` |
| E2 Retrieval Recall@4 (Dense / BM25 / Hybrid) | `evals/reports/phase10_ablations.json` | 0.80 / 1.00 / 0.90 | 20 RAG policy queries (offline lexical + BM25) |
| E3/E4 FAQ cache speedup (20 turns, 10 unique) | `evals/reports/phase10_ablations.json` | 2857.86ms -> 711.94ms | 10 cache hits, 10 LLM calls saved (`LLM_MODE=fake`) |
| `GET /healthz` p50 / p95 | `perf/report.md` | 4.42ms / 5.03ms | In-process `TestClient` (`n=50`, `ENV=ci`) |
| `GET /metrics` p50 / p95 | `perf/report.md` | 5.10ms / 6.57ms | In-process `TestClient` with stubbed store (`n=50`) |
| P0 PRD Requirements Traceability | `scripts/check_traceability.py` | 42/42 | `@pytest.mark.req(...)` coverage across `tests/` |

## Licence

Private portfolio project. No real company data is used.
