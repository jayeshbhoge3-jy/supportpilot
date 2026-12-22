"""Phase 6 escalation queue, admin auth, polling and sentiment triggers (PRD 6.5, 9.2).

Exercises the real FastAPI app against PostgreSQL, Redis and the seeded demo LLM:
admin login + token boundaries, the 5/min login limit, the escalation state machine
under row locks, human replies visible to customer polling, the 30/min polling limit
and the two-consecutive-turns negative-sentiment trigger.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterator
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient
from redis import Redis

from supportpilot.api.main import create_app
from supportpilot.app.agent.nodes import ESCALATION_MESSAGES
from supportpilot.app.auth import issue_admin_token
from supportpilot.cli.seed import DEMO_ADMIN_EMAIL, DEMO_ADMIN_PASSWORD
from supportpilot.config import Settings, get_settings

pytestmark = pytest.mark.integration

SSE_SPLIT = re.compile(r"\r?\n\r?\n")


def dsn() -> str:
    return get_settings().database_url.replace("postgresql+asyncpg://", "postgresql://")


def query(sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    with psycopg.connect(dsn()) as connection, connection.cursor() as cursor:
        cursor.execute(sql, params)
        return cursor.fetchall()


def execute(sql: str, params: tuple[Any, ...] = ()) -> None:
    with psycopg.connect(dsn(), autocommit=True) as connection, connection.cursor() as cursor:
        cursor.execute(sql, params)


def clear_rate_limits() -> None:
    redis = Redis.from_url(get_settings().redis_url, decode_responses=True)
    try:
        keys = list(redis.scan_iter("sp:rl:*"))
        if keys:
            redis.delete(*keys)
    finally:
        redis.close()


@pytest.fixture(autouse=True)
def _clean_rate_limits() -> Iterator[None]:
    clear_rate_limits()
    yield
    clear_rate_limits()


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    app = create_app(Settings(env="ci"))
    with TestClient(app) as test_client:
        yield test_client


def parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in SSE_SPLIT.split(body):
        name: str | None = None
        data: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data.append(line[len("data:") :].lstrip())
        if name is not None:
            payload = json.loads("\n".join(data)) if data else {}
            events.append((name, payload))
    return events


def token_text(events: list[tuple[str, dict[str, Any]]]) -> str:
    return "".join(str(data.get("text", "")) for name, data in events if name == "token")


def login_customer(client: TestClient, persona: str = "maya") -> dict[str, str]:
    response = client.post("/v1/auth/demo-login", json={"persona_id": persona})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def new_conversation(client: TestClient, headers: dict[str, str]) -> str:
    response = client.post("/v1/conversations", headers=headers)
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


def send(client: TestClient, headers: dict[str, str], conversation_id: str, text: str):
    response = client.post(
        f"/v1/conversations/{conversation_id}/messages",
        headers=headers,
        json={"text": text},
    )
    assert response.status_code == 200, response.text
    return response


def admin_login(
    client: TestClient,
    email: str = DEMO_ADMIN_EMAIL,
    password: str = DEMO_ADMIN_PASSWORD,
) -> tuple[str, dict[str, Any]]:
    response = client.post(
        "/v1/admin/login",
        json={"email": email, "password": password},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    return body["access_token"], body


def admin_headers(client: TestClient) -> dict[str, str]:
    token, _ = admin_login(client)
    return {"Authorization": f"Bearer {token}"}


def start_escalation(
    client: TestClient,
    headers: dict[str, str],
    *,
    text: str = "I want to talk to a person.",
) -> tuple[str, list[tuple[str, dict[str, Any]]], dict[str, Any]]:
    conversation_id = new_conversation(client, headers)
    events = parse_sse(send(client, headers, conversation_id, text).text)
    handoffs = [data for name, data in events if name == "handoff"]
    assert len(handoffs) == 1, events
    return conversation_id, events, handoffs[0]


def test_admin_login_token_boundaries_and_read_only_role(client: TestClient) -> None:
    settings = Settings(env="ci")
    missing = client.get("/v1/admin/escalations")
    assert missing.status_code == 401
    assert missing.headers["content-type"].startswith("application/problem+json")
    assert missing.headers["www-authenticate"] == "Bearer"

    invalid = client.get("/v1/admin/escalations", headers={"Authorization": "Bearer not-a-jwt"})
    assert invalid.status_code == 401
    assert invalid.json()["type"].endswith("/unauthorized")

    customer = login_customer(client, "maya")
    forbidden = client.get("/v1/admin/escalations", headers=customer)
    assert forbidden.status_code == 403
    assert forbidden.headers["content-type"].startswith("application/problem+json")
    assert forbidden.json()["type"].endswith("/forbidden")
    forbidden_claim = client.post(f"/v1/admin/escalations/{uuid.uuid4()}/claim", headers=customer)
    assert forbidden_claim.status_code == 403
    assert forbidden_claim.json()["type"].endswith("/forbidden")
    assert client.post("/v1/admin/logout").status_code == 401
    assert client.post("/v1/admin/logout", headers=customer).status_code == 403

    # A valid admin token is not a customer token.
    admin = admin_headers(client)
    admin_id = query("SELECT id FROM admin_users WHERE email = %s", (DEMO_ADMIN_EMAIL,))[0][0]
    execute("UPDATE admin_users SET last_login_at = NULL WHERE id = %s", (admin_id,))
    token, body = admin_login(
        client, email=f"  {DEMO_ADMIN_EMAIL.upper()}  ", password=DEMO_ADMIN_PASSWORD
    )
    assert token
    assert body["token_type"] == "bearer"  # noqa: S105 - token scheme, not a secret
    assert body["expires_at"]
    assert body["admin"] == {
        "id": str(admin_id),
        "email": DEMO_ADMIN_EMAIL,
        "display_name": "Northlane Admin",
        "role": "admin",
    }
    last_login = query("SELECT last_login_at FROM admin_users WHERE id = %s", (admin_id,))[0][0]
    assert last_login is not None
    assert client.get("/v1/conversations", headers=admin).status_code == 401

    listing = client.get("/v1/admin/escalations", headers={"Authorization": f"Bearer {token}"})
    assert listing.status_code == 200
    assert isinstance(listing.json()["items"], list)
    assert client.post("/v1/admin/logout", headers=admin).status_code == 204

    bad = client.post(
        "/v1/admin/login",
        json={"email": DEMO_ADMIN_EMAIL, "password": "not-the-password"},
    )
    assert bad.status_code == 401
    assert bad.headers["content-type"].startswith("application/problem+json")
    assert bad.json()["type"].endswith("/invalid-credentials")
    assert bad.headers["www-authenticate"] == "Bearer"
    unknown = client.post(
        "/v1/admin/login",
        json={"email": "nobody@supportpilot.demo", "password": DEMO_ADMIN_PASSWORD},
    )
    assert unknown.status_code == 401
    assert unknown.json()["type"].endswith("/invalid-credentials")

    read_only_token, _ = issue_admin_token(settings, uuid.uuid4(), role="read_only")
    read_only = {"Authorization": f"Bearer {read_only_token}"}
    assert client.get("/v1/admin/escalations", headers=read_only).status_code == 200
    escalation_id = uuid.uuid4()
    for path, payload in (
        (f"/v1/admin/escalations/{escalation_id}/claim", None),
        (f"/v1/admin/escalations/{escalation_id}/reply", {"message": "Hello"}),
        (f"/v1/admin/escalations/{escalation_id}/resolve", {"note": "Done"}),
    ):
        response = client.post(path, headers=read_only, json=payload)
        assert response.status_code == 403, (path, response.text)
        assert response.json()["type"].endswith("/forbidden")


def test_admin_login_is_rate_limited_per_ip(client: TestClient) -> None:
    for _ in range(5):
        response = client.post(
            "/v1/admin/login",
            json={"email": DEMO_ADMIN_EMAIL, "password": "wrong-password"},
        )
        assert response.status_code == 401

    limited = client.post(
        "/v1/admin/login",
        json={"email": DEMO_ADMIN_EMAIL, "password": DEMO_ADMIN_PASSWORD},
    )
    assert limited.status_code == 429
    assert limited.headers["content-type"].startswith("application/problem+json")
    assert limited.headers["retry-after"] == "60"
    body = limited.json()
    assert body["type"].endswith("/rate-limited")
    assert body["status"] == 429


def test_escalation_lifecycle_reply_polling_resolve_and_audit(client: TestClient) -> None:
    maya = login_customer(client, "maya")
    conversation_id, events, handoff = start_escalation(
        client,
        maya,
        text="I want to talk to a person. My email is maya@example.com.",
    )
    names = [name for name, _ in events]
    assert names[0] == "run_started"
    assert names[-1] == "done"
    assert names.index("handoff") < names.index("done")
    assert token_text(events) == ESCALATION_MESSAGES["explicit_request"]
    escalation_id = uuid.UUID(handoff["escalation_id"])
    handoff_created_at = handoff["created_at"]

    rows = query(
        "SELECT reason_code, status, summary, assigned_admin, claimed_at "
        "FROM escalations WHERE id = %s",
        (escalation_id,),
    )
    assert len(rows) == 1
    reason_code, status, summary, assigned_admin, claimed_at = rows[0]
    assert (reason_code, status, assigned_admin, claimed_at) == (
        "explicit_request",
        "open",
        None,
        None,
    )
    summary_lines = summary.splitlines()
    assert len(summary_lines) == 5
    assert summary_lines[0] == "Wanted: I want to talk to a person. My email is <EMAIL_1>."
    assert "maya@example.com" not in summary
    assert summary_lines[1].startswith("Agent: classified as human_request")
    assert summary_lines[2].startswith("Unresolved: explicit request (run ")
    assert summary_lines[3] == "Orders/tickets: none"
    assert summary_lines[4] == "Reason: explicit_request"

    detail = client.get(f"/v1/conversations/{conversation_id}", headers=maya)
    assert detail.json()["status"] == "escalated"

    token, login_body = admin_login(client)
    admin_id = login_body["admin"]["id"]
    admin = {"Authorization": f"Bearer {token}"}

    listing = client.get("/v1/admin/escalations?status=open&limit=100", headers=admin)
    assert listing.status_code == 200
    items = {item["id"]: item for item in listing.json()["items"]}
    assert str(escalation_id) in items
    item = items[str(escalation_id)]
    assert item["conversation_id"] == conversation_id
    assert item["reason_code"] == "explicit_request"
    assert item["status"] == "open"
    assert item["summary"] == summary
    assert item["assigned_admin"] is None
    assert item["claimed_at"] is None
    assert item["resolved_at"] is None
    assert item["resolution_note"] is None
    assert client.get("/v1/admin/escalations?limit=1", headers=admin).json()["items"]
    assert len(client.get("/v1/admin/escalations?limit=1", headers=admin).json()["items"]) == 1

    unknown = uuid.uuid4()
    missing = client.post(f"/v1/admin/escalations/{unknown}/claim", headers=admin)
    assert missing.status_code == 404
    assert missing.json()["type"].endswith("/escalation-not-found")

    before_claim_reply = client.post(
        f"/v1/admin/escalations/{escalation_id}/reply",
        headers=admin,
        json={"message": "Hello there"},
    )
    assert before_claim_reply.status_code == 409
    assert before_claim_reply.json()["type"].endswith("/escalation-conflict")
    before_claim_resolve = client.post(
        f"/v1/admin/escalations/{escalation_id}/resolve",
        headers=admin,
        json={"note": "Done"},
    )
    assert before_claim_resolve.status_code == 409
    assert before_claim_resolve.json()["type"].endswith("/escalation-conflict")

    claimed = client.post(f"/v1/admin/escalations/{escalation_id}/claim", headers=admin)
    assert claimed.status_code == 200, claimed.text
    claimed_body = claimed.json()
    assert claimed_body["status"] == "claimed"
    assert claimed_body["assigned_admin"] == admin_id
    assert claimed_body["claimed_at"] is not None
    claimed_ids = {
        item["id"]
        for item in client.get(
            "/v1/admin/escalations?status=claimed&limit=100", headers=admin
        ).json()["items"]
    }
    assert str(escalation_id) in claimed_ids
    open_ids = {
        item["id"]
        for item in client.get("/v1/admin/escalations?status=open&limit=100", headers=admin).json()[
            "items"
        ]
    }
    assert str(escalation_id) not in open_ids

    second_claim = client.post(f"/v1/admin/escalations/{escalation_id}/claim", headers=admin)
    assert second_claim.status_code == 409
    assert second_claim.json()["type"].endswith("/escalation-conflict")

    blank_reply = client.post(
        f"/v1/admin/escalations/{escalation_id}/reply",
        headers=admin,
        json={"message": "   "},
    )
    assert blank_reply.status_code == 422
    assert blank_reply.json()["type"].endswith("/validation-failed")

    reply_text = "Hi Maya, I'm looking into your request now."
    reply = client.post(
        f"/v1/admin/escalations/{escalation_id}/reply",
        headers=admin,
        json={"message": f"  {reply_text}  "},
    )
    assert reply.status_code == 200, reply.text
    reply_body = reply.json()
    assert reply_body["role"] == "human_agent"
    assert reply_body["content"] == reply_text
    assert reply_body["citations"] == []
    assert reply_body["run_id"] is None
    assert reply_body["created_at"]
    message_id = reply_body["id"]
    stored = query(
        "SELECT role, content_masked FROM messages WHERE id = %s",
        (message_id,),
    )
    assert stored == [("human_agent", reply_text)]
    still_escalated = client.get(f"/v1/conversations/{conversation_id}", headers=maya)
    assert still_escalated.json()["status"] == "escalated"

    other_token, _ = issue_admin_token(Settings(env="ci"), uuid.uuid4(), role="admin")
    other_admin = {"Authorization": f"Bearer {other_token}"}
    wrong_reply = client.post(
        f"/v1/admin/escalations/{escalation_id}/reply",
        headers=other_admin,
        json={"message": "I'll take this one."},
    )
    assert wrong_reply.status_code == 403
    assert wrong_reply.json()["type"].endswith("/forbidden")
    wrong_resolve = client.post(
        f"/v1/admin/escalations/{escalation_id}/resolve",
        headers=other_admin,
        json={"note": "Resolved by the wrong admin"},
    )
    assert wrong_resolve.status_code == 403
    assert wrong_resolve.json()["type"].endswith("/forbidden")

    updates = client.get(
        f"/v1/conversations/{conversation_id}/updates",
        headers=maya,
        params={"since": handoff_created_at},
    )
    assert updates.status_code == 200, updates.text
    updates_body = updates.json()
    assert updates_body["conversation_id"] == conversation_id
    assert updates_body["status"] == "escalated"
    assert [message["role"] for message in updates_body["messages"]] == ["human_agent"]
    assert updates_body["messages"][0]["id"] == message_id
    assert updates_body["messages"][0]["content"] == reply_text
    cursor = updates_body["next_since"]
    assert cursor

    empty = client.get(
        f"/v1/conversations/{conversation_id}/updates",
        headers=maya,
        params={"since": cursor},
    )
    assert empty.status_code == 200
    assert empty.json()["messages"] == []
    assert empty.json()["next_since"] == cursor

    daniel = login_customer(client, "daniel")
    foreign = client.get(f"/v1/conversations/{conversation_id}/updates", headers=daniel)
    assert foreign.status_code == 404
    assert foreign.json()["type"].endswith("/conversation-not-found")

    blank_note = client.post(
        f"/v1/admin/escalations/{escalation_id}/resolve",
        headers=admin,
        json={"note": "   "},
    )
    assert blank_note.status_code == 422
    assert blank_note.json()["type"].endswith("/validation-failed")

    note = "Answered the customer's question; no further action needed."
    resolved = client.post(
        f"/v1/admin/escalations/{escalation_id}/resolve",
        headers=admin,
        json={"note": f"  {note}  "},
    )
    assert resolved.status_code == 200, resolved.text
    resolved_body = resolved.json()
    assert resolved_body["status"] == "resolved"
    assert resolved_body["resolution_note"] == note
    assert resolved_body["resolved_at"] is not None
    assert resolved_body["assigned_admin"] == admin_id
    assert resolved_body["claimed_at"] is not None

    reopened = client.get(f"/v1/conversations/{conversation_id}", headers=maya)
    assert reopened.status_code == 200
    assert reopened.json()["status"] == "open"
    assert any(
        message["role"] == "human_agent" and message["content"] == reply_text
        for message in reopened.json()["messages"]
    )
    resolved_ids = {
        item["id"]
        for item in client.get(
            "/v1/admin/escalations?status=resolved&limit=100", headers=admin
        ).json()["items"]
    }
    assert str(escalation_id) in resolved_ids

    for path, payload in (
        ("claim", None),
        ("reply", {"message": "One more thing"}),
        ("resolve", {"note": "Again"}),
    ):
        again = client.post(
            f"/v1/admin/escalations/{escalation_id}/{path}",
            headers=admin,
            json=payload,
        )
        assert again.status_code == 409, (path, again.text)
        assert again.json()["type"].endswith("/escalation-conflict")

    audit = query(
        "SELECT actor_type, actor_id, action, detail FROM audit_log "
        "WHERE entity_type = 'escalation' AND entity_id = %s ORDER BY id",
        (str(escalation_id),),
    )
    assert [row[2] for row in audit] == [
        "escalation.claim",
        "escalation.reply",
        "escalation.resolve",
    ]
    assert all(row[0] == "admin" and row[1] == admin_id for row in audit)
    assert audit[0][3]["status"] == "claimed"
    assert audit[0][3]["conversation_id"] == conversation_id
    assert audit[1][3]["message_id"] == message_id
    assert audit[1][3]["conversation_id"] == conversation_id
    assert audit[2][3]["status"] == "resolved"
    assert audit[2][3]["conversation_id"] == conversation_id


def test_updates_is_rate_limited_per_customer(client: TestClient) -> None:
    maya = login_customer(client, "maya")
    conversation_id = new_conversation(client, maya)
    path = f"/v1/conversations/{conversation_id}/updates"

    for _ in range(30):
        response = client.get(path, headers=maya)
        assert response.status_code == 200, response.text

    limited = client.get(path, headers=maya)
    assert limited.status_code == 429
    assert limited.headers["content-type"].startswith("application/problem+json")
    assert limited.headers["retry-after"] == "60"
    assert limited.json()["type"].endswith("/rate-limited")
    assert limited.json()["status"] == 429


def test_negative_sentiment_escalates_after_two_consecutive_turns(client: TestClient) -> None:
    maya = login_customer(client, "maya")
    conversation_id = new_conversation(client, maya)

    first_text = "I am furious. What is your return policy?"
    first = parse_sse(send(client, maya, conversation_id, first_text).text)
    first_names = [name for name, _ in first]
    assert first_names[-1] == "done"
    assert "handoff" not in first_names
    assert token_text(first)
    first_run_id = uuid.UUID(dict(first)["done"]["run_id"])
    first_run = query(
        "SELECT status, escalated, sentiment, intent FROM agent_runs WHERE id = %s",
        (first_run_id,),
    )
    assert first_run == [("completed", False, "very_negative", "policy_question")]
    assert query("SELECT id FROM escalations WHERE run_id = %s", (first_run_id,)) == []

    second_text = "This is a scam. What is your return policy?"
    second = parse_sse(send(client, maya, conversation_id, second_text).text)
    second_names = [name for name, _ in second]
    assert second_names[0] == "run_started"
    assert second_names[-1] == "done"
    assert "handoff" in second_names
    assert second_names.index("handoff") < second_names.index("done")
    assert token_text(second) == ESCALATION_MESSAGES["negative_sentiment"]
    handoff = dict(second)["handoff"]
    second_run_id = uuid.UUID(dict(second)["done"]["run_id"])
    assert query(
        "SELECT status, escalated, sentiment, intent FROM agent_runs WHERE id = %s",
        (second_run_id,),
    ) == [("escalated", True, "very_negative", "policy_question")]
    escalation = query(
        "SELECT id, reason_code, status, summary FROM escalations WHERE run_id = %s",
        (second_run_id,),
    )
    assert len(escalation) == 1
    escalation_id, reason_code, escalation_status, summary = escalation[0]
    assert (str(escalation_id), reason_code, escalation_status) == (
        handoff["escalation_id"],
        "negative_sentiment",
        "open",
    )
    assert summary.splitlines()[4] == "Reason: negative_sentiment"
    assert "Wanted: This is a scam. What is your return policy?" in summary
    detail = client.get(f"/v1/conversations/{conversation_id}", headers=maya)
    assert detail.json()["status"] == "escalated"
