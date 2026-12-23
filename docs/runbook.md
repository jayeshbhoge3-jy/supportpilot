# SupportPilot Operations Runbook

## 1. Bootstrapping Production Admin Access

Never run `supportpilot.cli.seed` in `ENV=prod`. Create the initial operator account manually:

```bash
docker compose -f deploy/docker-compose.prod.yml run --rm api \
  python -m supportpilot.cli.create_admin \
  --email ops@your-domain.example \
  --password "<strong-random-password>" \
  --name "Ops Lead" \
  --role admin
```

## 2. Rolling Deployment & Verification

```bash
./deploy/scripts/migrate.sh
docker compose -f deploy/docker-compose.prod.yml up -d --build
./deploy/scripts/wait_ready.sh https://your-domain.example
python3 scripts/smoke.py --base-url https://your-domain.example
```

## 3. Incident Playbooks

- **ChromaDB / BM25 Desync:** Run `POST /v1/admin/kb/reindex` from `/admin` -> KB tab, or execute:
  `docker compose -f deploy/docker-compose.prod.yml run --rm api python -m supportpilot.cli.reindex`
- **Provider Outage (`provider_outage` escalations spike):** Check `/readyz` and `/metrics` (`supportpilot_llm_fallbacks_total`). Switch `LLM_MODE=fake` only as an explicit maintenance fallback and redeploy.
- **Daily Token Budget Exhausted (`429 demo-budget`):** Inspect `sp:budget:tokens:YYYY-MM-DD` in Redis or adjust `DAILY_TOKEN_BUDGET` carefully before restarting `api`.
- **Poisoned KB Document Uploaded:** Archive via `DELETE /v1/admin/kb/documents/{id}` in `/admin` -> KB tab; vectors are deleted and `kb_changed` + FAQ cache invalidation fire immediately.
- **Secret Rotation (`JWT_SECRET` / `ADMIN_SESSION_SECRET`):** Update `.env`, restart `api` + `worker` cleanly (existing sessions expire immediately).

## 4. Backup & Restore

- **Backup:** `./deploy/scripts/backup.sh ./backups` (dumps PostgreSQL custom archive + SHA-256 checksum).
- **Restore:** `./deploy/scripts/restore.sh ./backups/<timestamp>` (restores Postgres and rebuilds ChromaDB from `kb_chunks`).
