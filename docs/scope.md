# SupportPilot Scope & Product Boundaries

## Included (Northlane Store Support MVP)

- **Customer Channels:** Streaming SSE web chat (`/`), deterministic 5-persona demo selector (`Maya`, `Daniel`, `Priya`, `Tom`, `Lena`), multi-conversation history, citation viewer drawer, confirmation cards, and live human-handoff polling.
- **Agent Workflows:** Order status lookup (`lookup_order`, `list_recent_orders`), grounded KB policy Q&A with numbered citations (`[n]`), refund eligibility & confirmation-gated `request_refund`, confirmation-gated `create_ticket` & `get_ticket`, and automatic escalation.
- **Admin Console (`/admin`):** Separate Argon2id + admin JWT auth (`admin` and `read_only`), escalation triage queue (filter, transcript viewer, claim, reply, resolve, inspect run), run waterfall explorer (node timings, scores, tool calls, chunks, Langfuse trace link), KB document management (upload, archive, reindex), and eval run dashboard.
- **Safety & Governance:** 6-layer guardrails, 40-case OWASP adversarial suite, 60-case golden eval + CI regression gate, P0 requirement traceability check, and containerized deployment stack.

## Deliberately Out of Scope

- Live payment processor / Stripe chargebacks or shipping carrier webhooks (synthetic Northlane Store ledger only).
- Real external customer registration or OAuth SSO (scoped to demo personas on customer side and Argon2id admins on `/admin`).
- Arbitrary file execution or code generation tools (strict allow-listed domain tools only).
