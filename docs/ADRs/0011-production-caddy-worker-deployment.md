# ADR 0011: Containerized Caddy + FastAPI + arq Topology and Backup/Restore

- Status: accepted
- Date: 2026-12-23

## Context

Production deployment requires TLS termination, SSE pass-through without response buffering, isolated internal data stores, background maintenance jobs, and tested database/vector recovery.

## Decision

Run non-root `api` and `web` containers behind Caddy (`flush_interval -1` for SSE and HSTS/security headers), keep PostgreSQL, Redis, and ChromaDB on an internal-only Docker network (`internal: true`), execute ingestion, eval persistence, retention sweeps, demo reseed, and consistency checks via `arq` (`WorkerSettings`), and bootstrap production operators via `python -m supportpilot.cli.create_admin`.

## Consequences

- ChromaDB backups derive cleanly by backing up PostgreSQL via `deploy/scripts/backup.sh` and running `reindex` on restore (`deploy/scripts/restore.sh`).
