"""Admin runs list, run detail waterfall, and cursor validation tests (PRD 9.2, FR-35)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from supportpilot.api.deps import (
    get_escalation_service,
    get_rate_limiter,
    get_settings_dep,
    get_store,
)
from supportpilot.api.errors import Problem, problem_response
from supportpilot.api.routers.admin import router as admin_router
from supportpilot.api.routers.conversations import router as conversations_router
from supportpilot.app.auth import issue_admin_token, issue_customer_token
from supportpilot.app.security.rate_limit import InMemoryRateLimiter
from supportpilot.config import Settings
from supportpilot.domain.chat import (
    InvalidCursorError,
    RunChunkView,
    RunDetailView,
    RunScoresView,
    RunStepView,
    RunSummaryView,
    RunToolCallView,
)

ADMIN_ID = uuid.UUID("22222222-2222-2222-2222-222222222222")
CUSTOMER_ID = uuid.UUID("11111111-1111-4111-8111-111111111111")
RUN_ID = uuid.UUID("33333333-3333-4333-8333-333333333333")
CONVERSATION_ID = uuid.UUID("44444444-4444-4444-8444-444444444444")


class FakeStore:
    def __init__(self) -> None:
        self.list_calls: list[dict[str, Any]] = []

    async def list_runs(self, **kwargs: Any) -> tuple[list[RunSummaryView], str | None]:
        self.list_calls.append(kwargs)
        if kwargs.get("cursor") == "bad-cursor":
            raise InvalidCursorError("bad cursor")
        summary = RunSummaryView(
            id=RUN_ID,
            conversation_id=CONVERSATION_ID,
            status="completed",
            intent="policy_question",
            confidence=0.92,
            sentiment="neutral",
            escalated=False,
            prompt_tokens=120,
            completion_tokens=45,
            cost_usd_shadow=Decimal("0.000180"),
            ttft_ms=110,
            latency_ms=420,
            config_hash="abc12345",
            langfuse_trace_id="trace-1",
            error_code=None,
            started_at=datetime(2026, 12, 23, 10, 0, tzinfo=UTC),
            ended_at=datetime(2026, 12, 23, 10, 0, 1, tzinfo=UTC),
        )
        return [summary], "next-page-cursor"

    async def get_run(self, run_id: uuid.UUID) -> RunDetailView | None:
        if run_id != RUN_ID:
            return None
        return RunDetailView(
            id=RUN_ID,
            conversation_id=CONVERSATION_ID,
            status="completed",
            intent="policy_question",
            confidence=0.92,
            sentiment="neutral",
            escalated=False,
            prompt_tokens=120,
            completion_tokens=45,
            cost_usd_shadow=Decimal("0.000180"),
            ttft_ms=110,
            latency_ms=420,
            config_hash="abc12345",
            langfuse_trace_id="trace-1",
            error_code=None,
            started_at=datetime(2026, 12, 23, 10, 0, tzinfo=UTC),
            ended_at=datetime(2026, 12, 23, 10, 0, 1, tzinfo=UTC),
            steps=(
                RunStepView(ordinal=1, node="sanitize", duration_ms=5, payload={"pii_masked": 0}),
                RunStepView(
                    ordinal=2,
                    node="retrieve",
                    duration_ms=180,
                    payload={"best_score": 1.25},
                ),
            ),
            tool_calls=(
                RunToolCallView(
                    tool_name="lookup_order",
                    outcome="ok",
                    duration_ms=18,
                    args_masked={"order_number": "NL-10042"},
                    result_masked={"status": "delivered"},
                ),
            ),
            chunks=(
                RunChunkView(
                    chunk_id="chunk-1",
                    title="Return Window",
                    heading_path="Returns > Window",
                    source_path="kb/returns.md",
                    text="Returns are accepted within 30 days.",
                    score=1.25,
                    fused_score=0.032,
                    dense_score=0.81,
                    keyword_score=4.2,
                ),
            ),
            scores=RunScoresView(c_intent=0.92, c_evidence=0.95, c_verify=1.0, combined=0.95),
        )

    async def list_conversations(
        self, customer_id: uuid.UUID, *, limit: int = 20, cursor: str | None = None
    ) -> tuple[list[Any], str | None]:
        del customer_id, limit
        if cursor == "bad-cursor":
            raise InvalidCursorError("bad cursor")
        return [], None


class UnusedEscalationService:
    pass


def _build_client(store: FakeStore, settings: Settings) -> TestClient:
    app = FastAPI()

    @app.exception_handler(Problem)
    async def _problem_handler(request: Any, exc: Problem) -> Any:
        return problem_response(request, exc)

    app.include_router(admin_router)
    app.include_router(conversations_router)
    app.dependency_overrides[get_settings_dep] = lambda: settings
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_escalation_service] = UnusedEscalationService
    app.dependency_overrides[get_rate_limiter] = lambda: InMemoryRateLimiter()
    return TestClient(app)


@pytest.mark.req("FR-35")
def test_admin_runs_list_filters_pagination_and_detail() -> None:
    settings = Settings(
        env="ci",
        jwt_secret="customer-test-secret-that-is-long-enough",  # noqa: S106 - test secret
        admin_session_secret="admin-session-test-secret-long-enough",  # noqa: S106 - test secret
    )
    store = FakeStore()
    client = _build_client(store, settings)
    token, _ = issue_admin_token(settings, ADMIN_ID, role="read_only")
    headers = {"Authorization": f"Bearer {token}"}

    listing = client.get(
        "/v1/admin/runs?status=completed&intent=policy_question&escalated=false&limit=25",
        headers=headers,
    )
    assert listing.status_code == 200
    body = listing.json()
    assert body["next_cursor"] == "next-page-cursor"
    assert len(body["items"]) == 1
    assert body["items"][0]["id"] == str(RUN_ID)
    assert body["items"][0]["cost_usd_shadow"] == "0.000180"
    assert store.list_calls[0]["status"] == "completed"
    assert store.list_calls[0]["intent"] == "policy_question"
    assert store.list_calls[0]["escalated"] is False
    assert store.list_calls[0]["limit"] == 25

    detail = client.get(f"/v1/admin/runs/{RUN_ID}", headers=headers)
    assert detail.status_code == 200
    detail_body = detail.json()
    assert len(detail_body["steps"]) == 2
    assert detail_body["steps"][1]["node"] == "retrieve"
    assert detail_body["tool_calls"][0]["tool_name"] == "lookup_order"
    assert detail_body["chunks"][0]["title"] == "Return Window"
    assert detail_body["scores"]["combined"] == 0.95

    missing = client.get(f"/v1/admin/runs/{uuid.uuid4()}", headers=headers)
    assert missing.status_code == 404
    assert missing.json()["type"].endswith("/run-not-found")


@pytest.mark.req("FR-35")
def test_invalid_pagination_cursor_returns_422_on_runs_and_conversations() -> None:
    settings = Settings(
        env="ci",
        jwt_secret="customer-test-secret-that-is-long-enough",  # noqa: S106 - test secret
        admin_session_secret="admin-session-test-secret-long-enough",  # noqa: S106 - test secret
    )
    store = FakeStore()
    client = _build_client(store, settings)
    admin_token, _ = issue_admin_token(settings, ADMIN_ID, role="admin")
    customer_token, _ = issue_customer_token(settings, CUSTOMER_ID)

    runs_bad = client.get(
        "/v1/admin/runs?cursor=bad-cursor",
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert runs_bad.status_code == 422
    assert runs_bad.json()["type"].endswith("/invalid-cursor")

    convos_bad = client.get(
        "/v1/conversations?cursor=bad-cursor",
        headers={"Authorization": f"Bearer {customer_token}"},
    )
    assert convos_bad.status_code == 422
    assert convos_bad.json()["type"].endswith("/invalid-cursor")
