# Spike notes

Dates and numbers recorded during Phase 0 and Phase 2. These are engineering notes,
not marketing numbers.

## 2026-12-13 - Python and uv

- The system default is Python 3.14, outside the PRD range `>=3.12,<3.14`.
- `uv python install 3.12` was used; `.python-version` pins 3.12 and the lock file
  records the interpreter.
- Windows PowerShell reports uv progress on stderr, which can look like a non-zero exit
  in scripts. Set `$env:UV_NO_PROGRESS="1"` in local scripts.

## 2026-12-13 - Docker and stores

- Docker Desktop was not running at the start; starting it made the engine available.
- Local ports: PostgreSQL 5433, Redis 6380, Chroma 8001.
- Chroma was initially pinned to `1.0.0`; the Python client resolved to 1.5.9, so the
  compose image was aligned to `chromadb/chroma:1.5.9`. The `/api/v2/heartbeat` probe
  reports healthy.
- `pgcrypto` is required for `gen_random_uuid()`. The initial Alembic migration creates
  the extension before the tables.

## 2026-12-13 - OpenAI SDK 3.68 uses httpx2

- The installed OpenAI Python SDK is 3.68.0 and depends on `httpx2` 2.18.1, not `httpx`.
- `default_client_factory` deliberately disables SDK retries (`max_retries=0`) so the
  gateway observes and logs every attempt.
- Mock-transport tests use `httpx2.MockTransport`; the gateway catches `openai.OpenAIError`
  and `TimeoutError`, so raw transport exceptions never reach graph nodes.

## 2026-12-13 - Tool-calling contract test

- No provider keys are configured yet. Live smoke tests are written and skipped by
  default (`pytest -m live`).
- Until the contract test runs, only FakeLLM is used in development and CI. The model
  allow-list in `docs/free-tier-snapshot.md` marks every live model as pending.

## 2026-12-13 - Storage choices

- Emails use lowercase `text` plus a CHECK constraint instead of `citext`, to avoid an
  extension dependency; application code normalizes before insert.
- Money is `NUMERIC(10,2)` and Python `Decimal` end to end.
- Refund evaluation is pure and covered by Hypothesis property tests. The decision order
  is part of the contract: invalid amount, status, window, remaining, human limit, daily
  cap, auto limit.
