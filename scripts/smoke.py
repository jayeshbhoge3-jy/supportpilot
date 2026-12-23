"""Post-deployment end-to-end smoke check (PRD 11.4, Phase 12)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import httpx


def run_smoke(base_url: str, *, timeout_s: float = 15.0) -> list[str]:
    checks: list[str] = []
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s) as client:
        hz = client.get("/healthz")
        hz.raise_for_status()
        if hz.json().get("status") != "ok":
            raise AssertionError(f"/healthz returned unexpected payload: {hz.text}")
        checks.append("/healthz ok")

        rz = client.get("/readyz")
        rz.raise_for_status()
        if rz.json().get("status") != "ok":
            raise AssertionError(f"/readyz not ready: {rz.text}")
        checks.append("/readyz ok")

        personas = client.get("/v1/personas")
        personas.raise_for_status()
        items = personas.json()
        if not isinstance(items, list) or not items:
            raise AssertionError("/v1/personas returned empty list")
        checks.append(f"/v1/personas ok ({len(items)})")

        login = client.post(
            "/v1/auth/demo-login",
            json={"persona_id": items[0]["persona_id"]},
        )
        login.raise_for_status()
        token = login.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        checks.append("/v1/auth/demo-login ok")

        conv = client.post("/v1/conversations", headers=headers)
        conv.raise_for_status()
        conv_id = conv.json()["id"]
        checks.append(f"/v1/conversations created ({conv_id})")

        msg = client.post(
            f"/v1/conversations/{conv_id}/messages",
            headers={**headers, "Accept": "text/event-stream"},
            json={"text": "Where is order NL-10042?"},
        )
        msg.raise_for_status()
        body = msg.text
        if "run_started" not in body or "done" not in body:
            raise AssertionError(f"SSE turn missing run_started/done events: {body[:200]}")
        checks.append("/v1/conversations/{id}/messages streamed cleanly")

    return checks


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SupportPilot HTTP smoke verification.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args(argv)
    for line in run_smoke(args.base_url):
        print(f"PASS: {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
