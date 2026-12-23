#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${1:-http://127.0.0.1:8000}"
MAX_WAIT_S="${MAX_WAIT_S:-60}"
elapsed=0

echo "Waiting for $BASE_URL/readyz (timeout=${MAX_WAIT_S}s)..."
until curl -fsS "$BASE_URL/readyz" >/dev/null 2>&1; do
  if [ "$elapsed" -ge "$MAX_WAIT_S" ]; then
    echo "Timed out waiting for $BASE_URL/readyz" >&2
    exit 1
  fi
  sleep 2
  elapsed=$((elapsed + 2))
done
echo "Ready at $BASE_URL/readyz"
