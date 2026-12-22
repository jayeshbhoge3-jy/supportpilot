"""Admin route authorisation matrix (PRD 10.8, 10.9 item 2).

Every protected route under /v1/admin must reject anonymous requests with 401 and
customer tokens with 403; read-only admins can only read; writable admins pass the
auth layer. The route list is derived from the real admin router, so a new admin
route that is not added to this matrix fails the test.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from supportpilot.api.deps import (
    get_escalation_service,
    get_rate_limiter,
    get_settings_dep,
)
from supportpilot.api.errors import Problem, problem_response
from supportpilot.api.routers.admin import router as admin_router
from supportpilot.app.auth import issue_admin_token, issue_customer_token
from supportpilot.app.security.rate_limit import InMemoryRateLimiter
from supportpilot.config import Settings
from supportpilot.domain.escalation import EscalationNotFoundError

ADMIN_ID = uuid.UUID("22222222-2222-2222-2222-222222222222")
CUSTOMER_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")
ESCALATION_ID = uuid.uuid4()

# Protected routes and the request body each handler expects. The public login
# route is covered separately below.
PROTECTED_ROUTES: dict[tuple[str, str], dict[str, Any] | None] = {
    ("POST", "/v1/admin/logout"): None,
    ("GET", "/v1/admin/escalations"): None,
    ("POST", "/v1/admin/escalations/{escalation_id}/claim"): None,
    ("POST", "/v1/admin/escalations/{escalation_id}/reply"): {"message": "Hello"},
    ("POST", "/v1/admin/escalations/{escalation_id}/resolve"): {"note": "Done"},
}


class FakeEscalationService:
    async def authenticate(self, email: str, password: str) -> None:
        del email, password
        return None

    async def list_escalations(self, *, status: str | None = None, limit: int = 50) -> list[Any]:
        del status, limit
        return []

    async def claim(self, escalation_id: uuid.UUID, admin_id: uuid.UUID) -> Any:
        del escalation_id, admin_id
        raise EscalationNotFoundError("missing")

    async def reply(self, escalation_id: uuid.UUID, admin_id: uuid.UUID, message: str) -> Any:
        del escalation_id, admin_id, message
        raise EscalationNotFoundError("missing")

    async def resolve(self, escalation_id: uuid.UUID, admin_id: uuid.UUID, note: str) -> Any:
        del escalation_id, admin_id, note
        raise EscalationNotFoundError("missing")


def build_app(settings: Settings) -> FastAPI:
    app = FastAPI()

    @app.exception_handler(Problem)
    async def _problem_handler(request: Any, exc: Problem) -> Any:
        return problem_response(request, exc)

    app.include_router(admin_router)
    app.dependency_overrides[get_settings_dep] = lambda: settings
    app.dependency_overrides[get_escalation_service] = FakeEscalationService
    app.dependency_overrides[get_rate_limiter] = lambda: InMemoryRateLimiter()
    return app


@pytest.fixture
def settings() -> Settings:
    return Settings(
        env="ci",
        jwt_secret="customer-test-secret-that-is-long-enough",  # noqa: S106 - test secret
        admin_session_secret="admin-session-test-secret-long-enough",  # noqa: S106 - test secret
    )


@pytest.fixture
def client(settings: Settings) -> TestClient:
    return TestClient(build_app(settings))


def _url(path: str) -> str:
    return path.replace("{escalation_id}", str(ESCALATION_ID))


def test_matrix_covers_every_protected_admin_route() -> None:
    registered = {
        (method, route.path)
        for route in admin_router.routes
        if isinstance(route, APIRoute)
        for method in sorted(route.methods or ())
        if route.path != "/v1/admin/login"
    }
    assert registered == set(PROTECTED_ROUTES)


def test_anonymous_and_customer_tokens_are_rejected_on_every_admin_route(
    client: TestClient, settings: Settings
) -> None:
    customer_token, _ = issue_customer_token(settings, CUSTOMER_ID)
    customer = {"Authorization": f"Bearer {customer_token}"}

    for (method, path), body in PROTECTED_ROUTES.items():
        url = _url(path)

        anonymous = client.request(method, url, json=body)
        assert anonymous.status_code == 401, (method, path, anonymous.text)
        assert anonymous.headers["content-type"].startswith("application/problem+json")
        assert anonymous.headers["www-authenticate"] == "Bearer"
        assert anonymous.json()["type"].endswith("/unauthorized")

        forbidden = client.request(method, url, headers=customer, json=body)
        assert forbidden.status_code == 403, (method, path, forbidden.text)
        assert forbidden.headers["content-type"].startswith("application/problem+json")
        assert forbidden.json()["type"].endswith("/forbidden")


def test_invalid_and_admin_tokens_are_not_interchangeable_on_every_admin_route(
    client: TestClient, settings: Settings
) -> None:
    invalid = {"Authorization": "Bearer not-a-jwt"}
    admin_token, _ = issue_admin_token(settings, ADMIN_ID, role="admin")
    admin = {"Authorization": f"Bearer {admin_token}"}

    for (method, path), body in PROTECTED_ROUTES.items():
        url = _url(path)

        rejected = client.request(method, url, headers=invalid, json=body)
        assert rejected.status_code == 401, (method, path, rejected.text)

        accepted = client.request(method, url, headers=admin, json=body)
        assert accepted.status_code not in {401, 403}, (method, path, accepted.text)
        # The fake service raises EscalationNotFoundError for the write handlers.
        if path.endswith(("/claim", "/reply", "/resolve")):
            assert accepted.status_code == 404, (method, path, accepted.text)
        elif method == "GET":
            assert accepted.status_code == 200
        else:
            assert accepted.status_code == 204


def test_read_only_admin_can_read_but_not_write(client: TestClient, settings: Settings) -> None:
    token, _ = issue_admin_token(settings, ADMIN_ID, role="read_only")
    headers = {"Authorization": f"Bearer {token}"}

    assert client.get("/v1/admin/escalations", headers=headers).status_code == 200
    assert client.post("/v1/admin/logout", headers=headers).status_code == 204
    for path, body in (
        (f"/v1/admin/escalations/{ESCALATION_ID}/claim", None),
        (f"/v1/admin/escalations/{ESCALATION_ID}/reply", {"message": "Hello"}),
        (f"/v1/admin/escalations/{ESCALATION_ID}/resolve", {"note": "Done"}),
    ):
        response = client.post(path, headers=headers, json=body)
        assert response.status_code == 403, (path, response.text)
        assert response.json()["type"].endswith("/forbidden")


def test_login_is_public_and_invalid_credentials_are_rejected(client: TestClient) -> None:
    response = client.post(
        "/v1/admin/login", json={"email": "admin@supportpilot.demo", "password": "wrong"}
    )
    assert response.status_code == 401
    assert response.json()["type"].endswith("/invalid-credentials")
