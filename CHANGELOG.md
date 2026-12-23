# Changelog

All notable changes to SupportPilot are documented in this file.

## [0.1.0] - 2026-12-23

### Added
- **Phases 0–7:** Foundation, domain refund engine, LLM gateway with circuit breaker and Redis quotas, customer/order slice, confirmation interrupts + idempotency, hybrid Dense + BM25 + RRF RAG + citations, 6-layer guardrails + confidence gating + escalation workflow + 40-case OWASP adversarial suite.
- **Phase 8:** Hardened `LangfuseSink` confirmation-interrupt trace lifecycle, strict keyset cursor validation (`422 invalid-cursor`), retention-windowed `/metrics`, modular chat + `/admin` runs/waterfall UI, and WCAG AA contrast + focus-trap accessibility fixes.
- **Phase 9:** 60-case Golden Dataset v1 (`dev` + `held_out`), 30 calibrated human labels, Layer B + RAGAS/LLM-judge harness with caching and throttling, `evals/baseline.json`, `evals/thresholds.yaml`, `evals/compare.py`, CI PR/nightly regression gates, and `scripts/check_traceability.py`.
- **Phase 10:** Redis FAQ response cache (`kb_changed` versioned invalidation) & query embedding cache, `FR-04` rolling summary for long conversations, Redis `DAILY_TOKEN_BUDGET` kill switch (`429 demo-budget`), `E2`–`E6` ablations runner + reports, `perf/locustfile.py` + `perf/benchmark.py`, and `docs/query-plans.md`.
- **Phase 11:** Admin conversation transcript API, KB document list/upload/archive/reindex API, Evals list/detail API, `arq` worker jobs (`ingest_document`, `reindex_all`, `run_eval`, `retention_sweep`, `reseed_demo`, `consistency_check`), and Playwright admin + accessibility E2E suite.
- **Phase 12:** Non-root multi-stage `api/Dockerfile` & `web/Dockerfile`, `deploy/docker-compose.prod.yml`, `deploy/Caddyfile` (HSTS + SSE flush), deploy/migrate/backup/restore/smoke scripts, `.github/workflows/deploy.yml`, `supportpilot.cli.create_admin`, ADRs `0003`–`0011`, architecture/scope/runbook documentation, updated security checklist, and Appendix F metrics ledger.
