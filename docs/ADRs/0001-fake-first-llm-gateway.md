# ADR 0001: FakeLLM first, live providers behind one gateway

- Status: accepted
- Date: 2026-12-13

## Context

The agent must be testable without network access, provider quotas or API keys. Free-tier
providers change models and rate limits, and a live model must never make unit tests
flaky. The PRD requires a deterministic test double and a gateway with retries, fallback,
circuit breaking and quota awareness.

## Decision

1. Define provider-neutral `Msg`, `ToolSpec`, `ToolCallRequest` and `LLMResult` in the
   domain; define the `LLMGateway` port.
2. Ship two adapters: `FakeLLM` (scripted, recorded, offline) and `Gateway`
   (OpenAI-compatible provider chain).
3. Select the adapter with `LLM_MODE=fake|live` at composition time. Fake mode is the
   default for development and CI.
4. Keep all provider-specific shapes inside `adapters/llm`; graph nodes never import the
   OpenAI SDK.

## Consequences

- Every graph and API test can run offline with exact tool sequences.
- Live behaviour is tested by marked smoke tests and evals, not by unit tests.
- A new provider only needs a base URL, key, model ID and price entry.
