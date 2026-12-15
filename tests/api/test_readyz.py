"""Real readiness check against the local compose stack (PRD FR-30)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from supportpilot.api.main import create_app
from supportpilot.config import Settings

pytestmark = pytest.mark.integration


def test_readyz_with_real_dependencies() -> None:
    app = create_app(Settings(env="ci", checkpointer="memory"))
    with TestClient(app) as client:
        response = client.get("/readyz")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ok"
    assert body["dependencies"] == {"postgres": "ok", "redis": "ok", "chroma": "ok"}
    assert body["providers"] == {"fake": "ok"}
