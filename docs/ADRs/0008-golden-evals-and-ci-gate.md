# ADR 0008: Golden Dataset, Deterministic CI Gate, and Nightly Eval

- Status: accepted
- Date: 2026-12-23

## Context

Prompt, retrieval, or model changes must be gated automatically against regressions before merging without requiring paid LLM keys on every pull request.

## Decision

Maintain a 60-case Golden Dataset v1 (`evals/golden/v1/cases.jsonl`) spanning dev and held-out splits with 30 human-calibrated labels (`human_labels.jsonl`). Run the deterministic Layer B + adversarial subset gate on every PR (`--suite deterministic --compare evals/baseline.json --fail-on-regression`) and enforce `scripts/check_traceability.py` over P0 `@pytest.mark.req(...)` markers. Run full RAGAS + LLM-as-judge (`Tier.JUDGE` with disk cache and throttling) nightly.

## Consequences

- Regressions in intent accuracy, tool-call accuracy, escalation recall, grounding faithfulness, or adversarial blocks fail CI deterministically.
