"""Health endpoint tests (PRD Phase 0 acceptance)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from supportpilot.api.main import create_app
from supportpilot.config import Settings


@pytest.mark.req("FR-30")
def test_healthz_returns_ok() -> None:
    app = create_app(Settings(env="ci", checkpointer="memory"))
    with TestClient(app) as client:
        response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.req("NFR-12")
def test_request_id_is_echoed() -> None:
    app = create_app(Settings(env="ci", checkpointer="memory"))
    with TestClient(app) as client:
        response = client.get("/healthz", headers={"X-Request-ID": "test-request-1"})
    assert response.headers["X-Request-ID"] == "test-request-1"


def test_request_id_is_generated() -> None:
    app = create_app(Settings(env="ci", checkpointer="memory"))
    with TestClient(app) as client:
        response = client.get("/healthz")
    assert response.headers.get("X-Request-ID")


def test_unknown_route_returns_problem_json() -> None:
    app = create_app(Settings(env="ci", checkpointer="memory"))
    with TestClient(app) as client:
        response = client.get("/nope")
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/problem+json")
    body = response.json()
    assert body["status"] == 404
    assert body["request_id"]


@pytest.mark.req("FR-30")
def test_readyz_reports_provider_state(monkeypatch: object) -> None:
    async def all_ok(settings: Settings) -> dict[str, str]:
        return {"postgres": "ok", "redis": "ok", "chroma": "ok"}

    monkeypatch.setattr(  # type: ignore[attr-defined]
        "supportpilot.api.health.check_dependencies", all_ok
    )
    app = create_app(Settings(env="ci", checkpointer="memory"))
    with TestClient(app) as client:
        response = client.get("/readyz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["providers"] == {"fake": "ok"}
