# ADR 0007: Langfuse Trace Lifecycle and PII-Masked Waterfall Observability

- Status: accepted
- Date: 2026-12-23

## Context

Operators need step-by-step latency, confidence, retrieval scores, and tool trace inspection without leaking customer PII or losing escalated runs when sampling (`TRACE_SAMPLE_RATE < 1.0`).

## Decision

Buffer unsampled spans/generations in `LangfuseSink` and replay the full trace when a run ends in `escalated`, `failed`, or `blocked`. Always persist masked `agent_runs`, `agent_steps`, and `tool_calls` rows to PostgreSQL to power the `/admin` waterfall UI and Prometheus `/metrics` endpoint. On confirmation interrupts, finalize the pre-interrupt trace segment (`awaiting_confirmation`) and resume cleanly under the same `run_id`.

## Consequences

- Every escalated or failed run retains a full trace even when sampled out of nominal traffic.
- All payloads pass through `bounded_masked_payload` before leaving the API process.
