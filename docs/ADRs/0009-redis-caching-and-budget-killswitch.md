# ADR 0009: Redis FAQ/Embedding Caches and Daily Token Budget Kill Switch

- Status: accepted
- Date: 2026-12-23

## Context

Repeated FAQ policy queries add avoidable latency and LLM token usage, while public demo deployments need a hard daily cost ceiling.

## Decision

Cache normalized query embeddings (`sp:emb:*`) and non-contextual policy answers (`sp:faq:v{kb_version}:*`) inside Redis with KB-version O(1) invalidation on `kb_changed`, bypassing cache whenever conversation history exists, injection risk is non-zero, or tools are invoked. Enforce `DAILY_TOKEN_BUDGET` (`sp:budget:tokens:YYYY-MM-DD`) before starting new turns (`429 demo-budget`), and compress conversations past 6 recent turns into `conversations.summary`.

## Consequences

- Cache backends fail open when Redis is unreachable without breaking core chat.
- Policy KB edits or archival immediately invalidate stale cached FAQ answers.
