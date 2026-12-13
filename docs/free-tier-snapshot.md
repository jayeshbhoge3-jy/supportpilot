# Free-tier snapshot

Last updated: **2026-12-13** (Phase 2).

Free tiers change. Re-verify every row before a release and update this file with the
date and source. Until provider keys are configured, rows marked *assumption* come from
the PRD (13 December 2026) and are not live-verified.

## LLM providers

| Provider | Assumed free allowance | SupportPilot budget | Verified |
| --- | --- | --- | --- |
| Groq | ~30 requests/min, daily request cap | `PROVIDER_QUOTAS=groq:30:1000`; primary router/agent | No key yet |
| Google Gemini | ~5-15 requests/min depending on model | `gemini:10:250`; secondary and judge family | No key yet |
| OpenRouter free models | ~20 requests/min, smaller daily cap | `openrouter:20:50`; last resort | No key yet |

Quotas are sliding windows in Redis (`sp:quota:*`). The circuit breaker is independent
of quota and opens after three failures in 60 seconds for 60 seconds.

## Model allow-list

Only models that pass the tool-calling contract test may enter the agent tier.

| Provider | Model | Tiers | Tool-calling contract |
| --- | --- | --- | --- |
| Groq | `llama-3.1-8b-instant` | router | Pending live key |
| Groq | `llama-3.3-70b-versatile` | agent | Pending live key |
| Google | `gemini-2.0-flash` | router, agent, judge | Pending live key |
| OpenRouter | `meta-llama/llama-3.3-70b-instruct:free` | agent (last resort) | Pending live key |

`pytest -m live` runs one smoke call per configured provider. It skips providers with no
key, so the default suite stays offline and deterministic.

## Other free tiers

| Service | Assumed allowance | Usage | Verified |
| --- | --- | --- | --- |
| Neon PostgreSQL | Free project, storage and compute caps | System of record; nightly dump | Pending deployment |
| Langfuse Cloud Hobby | Free trace/observation allowance | Traces, prompt versions, cost | Pending deployment |
| Vercel Hobby | Personal project hosting | Next.js frontend | Pending Phase 11 |
| AWS EC2 | Free-tier eligible instance + $1 billing alarm | API, worker, Caddy | Pending Phase 12 |
| GitHub Actions | Free minutes for public repos / included quota | Lint, tests, eval smoke | Active |

## Cost and quota rules

- Shadow cost uses public list prices in `src/supportpilot/adapters/llm/pricing.py`;
  free tiers bill $0, so this is a comparison metric, not spend.
- A daily token budget (`DAILY_TOKEN_BUDGET`) is enforced by the graph budget guard in a
  later phase. Quota windows already protect provider request limits.
- Cache FAQ answers only when the answer used no tool, and never cache a tool result
  (PRD FR-33; Phase 10).
