"""Admin route authorisation matrix (PRD 10.8, 10.9 item 2).

Every protected route under /v1/admin must reject anonymous requests with 401 and
customer tokens with 403; read-only admins can only read; writable admins pass the
auth layer. The route list is derived from the real admin router, so a new admin
route that is not added to this matrix fails the test.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from supportpilot.api.deps import (
    get_cache_backend,
    get_escalation_service,
    get_eval_store,
    get_ingest_service,
    get_kb_reloader,
    get_kb_store,
    get_rate_limiter,
    get_settings_dep,
    get_store,
    get_vector_index,
)
from supportpilot.api.errors import Problem, problem_response
from supportpilot.api.routers.admin import router as admin_router
from supportpilot.app.auth import issue_admin_token, issue_customer_token
from supportpilot.app.security.rate_limit import InMemoryRateLimiter
from supportpilot.config import Settings
from supportpilot.domain.chat import RunDetailView, RunScoresView
from supportpilot.domain.escalation import EscalationNotFoundError

ADMIN_ID = uuid.UUID("22222222-2222-2222-2222-222222222222")
CUSTOMER_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")
ESCALATION_ID = uuid.uuid4()
RUN_ID = uuid.uuid4()

# Protected routes and the request body each handler expects. The public login
# route is covered separately below.
PROTECTED_ROUTES: dict[tuple[str, str], dict[str, Any] | None] = {
    ("POST", "/v1/admin/logout"): None,
    ("GET", "/v1/admin/runs"): None,
    ("GET", "/v1/admin/runs/{run_id}"): None,
    ("GET", "/v1/admin/escalations"): None,
    ("POST", "/v1/admin/escalations/{escalation_id}/claim"): None,
    ("POST", "/v1/admin/escalations/{escalation_id}/reply"): {"message": "Hello"},
    ("POST", "/v1/admin/escalations/{escalation_id}/resolve"): {"note": "Done"},
    ("GET", "/v1/admin/conversations/{conversation_id}/messages"): None,
    ("GET", "/v1/admin/kb/documents"): None,
    ("POST", "/v1/admin/kb/documents"): None,
    ("DELETE", "/v1/admin/kb/documents/{document_id}"): None,
    ("POST", "/v1/admin/kb/reindex"): None,
    ("GET", "/v1/admin/evals"): None,
    ("GET", "/v1/admin/evals/{eval_run_id}"): None,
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

    async def list_conversation_messages(self, conversation_id: uuid.UUID) -> Any:
        del conversation_id
        return None


class FakeKbStore:
    async def list_documents(self, *, status: str | None = None, limit: int = 100) -> list[Any]:
        del status, limit
        return []

    async def get_document(self, document_id: uuid.UUID) -> None:
        del document_id
        return None


class FakeEvalStore:
    async def list_eval_runs(self, *, limit: int = 50) -> list[Any]:
        del limit
        return []

    async def get_eval_run(self, eval_run_id: uuid.UUID) -> None:
        del eval_run_id
        return None


class FakeVectorIndex:
    async def delete(self, chunk_ids: Any) -> None:
        del chunk_ids


class FakeIngestService:
    async def ingest_path(self, path: Any, *, source_path: str) -> Any:
        del path, source_path
        raise AssertionError("not called in auth matrix")

    async def reindex_all(self) -> Any:
        return type("Res", (), {"chunks": 0, "batches": 0, "documents": 0})()


class FakeRunStore:
    async def list_runs(self, **_: Any) -> tuple[list[Any], str | None]:
        return [], None

    async def get_run(self, run_id: uuid.UUID) -> RunDetailView | None:
        if run_id != RUN_ID:
            return None
        return RunDetailView(
            id=run_id,
            conversation_id=uuid.uuid4(),
            status="completed",
            intent="order_status",
            confidence=0.9,
            sentiment="neutral",
            escalated=False,
            prompt_tokens=12,
            completion_tokens=8,
            cost_usd_shadow=Decimal("0"),
            ttft_ms=120,
            latency_ms=400,
            config_hash="cfg",
            langfuse_trace_id=None,
            error_code=None,
            started_at=datetime.now(UTC),
            ended_at=datetime.now(UTC),
            scores=RunScoresView(),
        )


def build_app(settings: Settings) -> FastAPI:
    app = FastAPI()

    @app.exception_handler(Problem)
    async def _problem_handler(request: Any, exc: Problem) -> Any:
        return problem_response(request, exc)

    app.include_router(admin_router)
    app.dependency_overrides[get_settings_dep] = lambda: settings
    app.dependency_overrides[get_escalation_service] = FakeEscalationService
    app.dependency_overrides[get_store] = FakeRunStore
    app.dependency_overrides[get_kb_store] = FakeKbStore
    app.dependency_overrides[get_eval_store] = FakeEvalStore
    app.dependency_overrides[get_vector_index] = FakeVectorIndex
    app.dependency_overrides[get_ingest_service] = FakeIngestService
    app.dependency_overrides[get_cache_backend] = lambda: None
    app.dependency_overrides[get_kb_reloader] = lambda: None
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
    return (
        path.replace("{escalation_id}", str(ESCALATION_ID))
        .replace("{run_id}", str(RUN_ID))
        .replace("{conversation_id}", str(RUN_ID))
        .replace("{document_id}", str(RUN_ID))
        .replace("{eval_run_id}", str(RUN_ID))
    )


def test_matrix_covers_every_protected_admin_route() -> None:
    registered = {
        (method, route.path)
        for route in admin_router.routes
        if isinstance(route, APIRoute)
        for method in sorted(route.methods or ())
        if route.path != "/v1/admin/login"
    }
    assert registered == set(PROTECTED_ROUTES)


@pytest.mark.req("FR-36", "NFR-06")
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
        # The fake service raises EscalationNotFoundError / returns None for 404 handlers.
        if path.endswith(("/claim", "/reply", "/resolve", "/messages")) or path in {
            "/v1/admin/kb/documents/{document_id}",
            "/v1/admin/evals/{eval_run_id}",
        }:
            assert accepted.status_code == 404, (method, path, accepted.text)
        elif method == "POST" and path == "/v1/admin/kb/documents":
            assert accepted.status_code == 422, (method, path, accepted.text)
        elif method == "GET":
            assert accepted.status_code == 200
        else:
            assert accepted.status_code in {200, 204}, (method, path, accepted.text)


def test_read_only_admin_can_read_but_not_write(client: TestClient, settings: Settings) -> None:
    token, _ = issue_admin_token(settings, ADMIN_ID, role="read_only")
    headers = {"Authorization": f"Bearer {token}"}

    assert client.get("/v1/admin/escalations", headers=headers).status_code == 200
    assert client.get("/v1/admin/runs", headers=headers).status_code == 200
    assert client.get(f"/v1/admin/runs/{RUN_ID}", headers=headers).status_code == 200
    assert client.post("/v1/admin/logout", headers=headers).status_code == 204
    for method, path in (
        ("POST", f"/v1/admin/escalations/{ESCALATION_ID}/claim"),
        ("POST", f"/v1/admin/escalations/{ESCALATION_ID}/reply"),
        ("POST", f"/v1/admin/escalations/{ESCALATION_ID}/resolve"),
        ("POST", "/v1/admin/kb/documents"),
        ("DELETE", f"/v1/admin/kb/documents/{RUN_ID}"),
        ("POST", "/v1/admin/kb/reindex"),
    ):
        payload = (
            {"message": "Hello"}
            if path.endswith("/reply")
            else {"note": "Done"}
            if path.endswith("/resolve")
            else None
        )
        response = client.request(method, path, headers=headers, json=payload)
        assert response.status_code == 403, (method, path, response.text)
        assert response.json()["type"].endswith("/forbidden")


def test_login_is_public_and_invalid_credentials_are_rejected(client: TestClient) -> None:
    response = client.post(
        "/v1/admin/login", json={"email": "admin@supportpilot.demo", "password": "wrong"}
    )
    assert response.status_code == 401
    assert response.json()["type"].endswith("/invalid-credentials")
