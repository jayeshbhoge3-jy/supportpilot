#!/usr/bin/env bash
set -euo pipefail

BACKUP_DIR="${1:-./backups}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${BACKUP_DIR%/}/$STAMP"
mkdir -p "$OUT_DIR"

echo "Backing up PostgreSQL to $OUT_DIR/postgres.dump..."
docker compose -f deploy/docker-compose.prod.yml exec -T postgres \
  pg_dump -U "${POSTGRES_USER:-supportpilot}" -d "${POSTGRES_DB:-supportpilot}" -Fc \
  > "$OUT_DIR/postgres.dump"

sha256sum "$OUT_DIR/postgres.dump" > "$OUT_DIR/SHA256SUMS"
echo "Backup complete: $OUT_DIR"
