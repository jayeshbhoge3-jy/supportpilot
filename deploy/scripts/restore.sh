#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <backup_directory_with_postgres.dump>" >&2
  exit 1
fi

IN_DIR="${1%/}"
if [ ! -f "$IN_DIR/postgres.dump" ]; then
  echo "Missing $IN_DIR/postgres.dump" >&2
  exit 1
fi

if [ -f "$IN_DIR/SHA256SUMS" ]; then
  (cd "$IN_DIR" && sha256sum -c SHA256SUMS)
fi

echo "Restoring PostgreSQL from $IN_DIR/postgres.dump..."
cat "$IN_DIR/postgres.dump" | docker compose -f deploy/docker-compose.prod.yml exec -T postgres \
  pg_restore -U "${POSTGRES_USER:-supportpilot}" -d "${POSTGRES_DB:-supportpilot}" --clean --if-exists

echo "Rebuilding ChromaDB vector index from restored PostgreSQL chunks..."
docker compose -f deploy/docker-compose.prod.yml run --rm api python -m supportpilot.cli.reindex
echo "Restore complete."
