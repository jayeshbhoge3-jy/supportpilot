# SupportPilot Architecture

SupportPilot follows a strict hexagonal architecture enforced by `import-linter`:

```
api | worker | cli  -->  adapters  -->  app  -->  ports  -->  domain
```

`domain` has zero framework imports; money calculations use `Decimal` and database `NUMERIC(10, 2)`.

## Request & Graph Flow

1. **Ingress (`api/routers/conversations.py`):** Rate-limits per IP/customer and enforces the daily Redis token budget (`429 demo-budget` when exceeded).
2. **Sanitization (`L1–L3`):** Normalizes length, replaces PII with typed placeholders (`<EMAIL_1>`, `<PHONE_1>`, `<CARD_1>`, `<JWT_1>`), and computes injection risk (`none`, `medium`, `high`).
3. **Classification & Routing:** `classify` outputs intent, confidence, and sentiment JSON; pure functions route to `tool_agent`, `retrieve`, `respond`, or `escalate`.
4. **Hybrid Retrieval & Caching:** Checked against `sp:faq:v{kb_version}:*` for clean non-contextual policy questions; on miss, runs dense (cached via `sp:emb:*`) + in-process BM25 (`asyncio.gather`) + RRF (`k=60`) + optional cross-encoder reranking.
5. **Confirmation Interrupts (`FR-09`):** Write tools (`request_refund`, `create_ticket`) pause at `confirm` via LangGraph `interrupt(...)`, emitting `confirm_required` SSE and waiting for idempotent `POST /confirm`.
6. **Output Verification & Escalation (`L6`):** Validates citations `[n]`, authorized amounts, PII absence, and safe markup alongside `0.4*c_intent + 0.4*c_evidence + 0.2*c_verify >= T_conf`. Any failure rewrites once or escalates cleanly with a 5-line masked handoff summary.

## Observability & Stores

- **PostgreSQL (`adapters/db/`):** System of record for customers, orders, refunds, tickets, confirmations, masked messages, `agent_runs`, `agent_steps`, `tool_calls`, `escalations`, `kb_documents`, `kb_chunks`, `eval_runs`, `eval_results`, and `audit_log`.
- **ChromaDB + BM25:** Rebuildable vector and lexical indexes referencing `kb_chunks.id`.
- **Redis (`adapters/cache/`, `adapters/rate_limit.py`):** Sliding-window rate limits, provider quotas, FAQ/embedding caches, daily token counter, `kb_changed` pubsub, and `arq` task queue.
- **Langfuse + Prometheus:** `LangfuseSink` replays buffered spans for all escalated/failed runs; `/metrics` exposes retention-window Prometheus counters and histograms.
