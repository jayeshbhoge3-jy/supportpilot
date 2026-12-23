#!/usr/bin/env bash
set -euo pipefail

echo "Running Alembic migrations..."
docker compose -f deploy/docker-compose.prod.yml run --rm api alembic upgrade head
echo "Migrations complete."
