# ADR 0010: Separate Admin JWT, RBAC Matrix, and Audited Escalation Workflow

- Status: accepted
- Date: 2026-12-23

## Context

Customer session tokens and admin operator privileges must be cryptographically isolated, with every human intervention audited.

## Decision

Sign admin JWTs with a distinct `ADMIN_SESSION_SECRET` and audience (`supportpilot-admin`), verify operator passwords via Argon2id, enforce `read_only` vs `admin` role checks via `AdminDep`/`AdminWriterDep`, log every claim/reply/resolve transition to `audit_log`, and verify every admin route with `tests/unit/test_admin_auth_matrix.py`.

## Consequences

- Adding an unprotected `/v1/admin/*` route immediately fails `test_matrix_covers_every_protected_admin_route`.
- Customer tokens return `403 forbidden` across all admin routes.
