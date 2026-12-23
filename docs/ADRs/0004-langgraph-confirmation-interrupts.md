# ADR 0004: Human Confirmation Interrupts via LangGraph Checkpointer

- Status: accepted
- Date: 2026-12-15

## Context

Write tools (`request_refund`, `create_ticket`) must never execute purely on a model's tool call without explicit user approval and server-side idempotency.

## Decision

Pause graph execution at the `confirm` node using LangGraph `interrupt(...)` backed by `AsyncPostgresSaver` in production (`CHECKPOINTER=postgres`). Emit a structured `confirm_required` SSE card and persist the confirmation row with TTL and an idempotency key derived from `customer_id + idempotency_key`. Resume via `Command(resume={"decision": ...})`.

## Consequences

- Declined confirmations write zero business mutations.
- Re-sending the same `Idempotency-Key` replays stored SSE events without duplicating refunds or tickets.
