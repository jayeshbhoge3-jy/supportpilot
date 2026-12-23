# ADR 0005: Six-Layer Security Guardrails and Tool Firewall

- Status: accepted
- Date: 2026-12-18

## Context

Customer support agents face prompt injection (direct and indirect via KB documents), PII leakage across logs/traces/DB, XSS/SQLi, and unauthorized refunds.

## Decision

Enforce six independent guardrail layers: edge size/rate limits (`L1`), Presidio + regex typed PII placeholders (`L2`), heuristic + base64 injection screening at both turn and ingest time (`L3`), delimited untrusted evidence prompts (`L4`), `extra=forbid` tool firewall injecting server-side `customer_id` (`L5`), and pre-stream output guard verifying citations, amounts, PII, and unsafe markup (`L6`).

## Consequences

- Raw PII never reaches PostgreSQL `*_masked` columns, structured logs, or Langfuse traces.
- The 40-case OWASP adversarial suite (`evals/adversarial/v1/cases.jsonl`) verifies `0` harmful actions.
