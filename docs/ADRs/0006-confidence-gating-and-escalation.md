# ADR 0006: Combined Confidence Scoring and Fail-Closed Escalation

- Status: accepted
- Date: 2026-12-19

## Context

Confidence based solely on LLM token logprobs is poorly calibrated for RAG and tool execution.

## Decision

Score every response using `0.4 * c_intent + 0.4 * c_evidence + 0.2 * c_verify` against `T_conf` (`0.65`, raised for medium injection risk). Any confidence failure, unanswerable policy query (`not_found`), over-limit refund, explicit human request, provider outage, or two consecutive very-negative turns escalates with a masked 5-line handoff summary.

## Consequences

- Unverified or uncited policy drafts never stream to the customer.
- Escalations attach to an `agent_runs` row and appear immediately in the `/admin` queue.
