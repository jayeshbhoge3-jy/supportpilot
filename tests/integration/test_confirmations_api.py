"""Human-in-the-loop writes against PostgreSQL, the real graph and the demo LLM.

Acceptance (PRD Phase 4): no refund/ticket row exists without an approved
confirmation, repeating the same confirm call is idempotent, over-limit refunds
become pending_approval, and an expired confirmation cannot execute.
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

from supportpilot.api.main import create_app
from supportpilot.app.agent.nodes import ESCALATION_MESSAGES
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


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    app = create_app(Settings(env="ci"))
    with TestClient(app) as test_client:
        yield test_client


CLEAN_STATEMENTS = (
    "DELETE FROM refunds",
    "DELETE FROM confirmations",
    "DELETE FROM tickets",
    "DELETE FROM escalations",
    "DELETE FROM idempotency_keys",
)


@pytest.fixture(autouse=True)
def clean_writes() -> Iterator[None]:
    """Keep each Phase 4 test independent from refunds written by earlier tests."""
    for statement in CLEAN_STATEMENTS:
        execute(statement)
    yield
    for statement in CLEAN_STATEMENTS:
        execute(statement)


def login(client: TestClient, persona: str = "maya") -> dict[str, str]:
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


def confirm(
    client: TestClient,
    headers: dict[str, str],
    conversation_id: str,
    confirmation_id: str,
    decision: str = "approve",
    *,
    key: str | None = None,
):
    return client.post(
        f"/v1/conversations/{conversation_id}/confirm",
        headers={**headers, "Idempotency-Key": key or str(uuid.uuid4())},
        json={"confirmation_id": confirmation_id, "decision": decision},
    )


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


def card(events: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    for name, data in events:
        if name == "confirm_required":
            return data
    raise AssertionError(f"no confirm_required event in {[name for name, _ in events]}")


def refund_count(order_number: str = "NL-10042") -> int:
    rows = query(
        "SELECT count(*) FROM refunds r JOIN orders o ON o.id = r.order_id "
        "WHERE o.order_number = %s",
        (order_number,),
    )
    return int(rows[0][0])


def test_refund_is_only_written_after_approval_and_replays_once(client: TestClient) -> None:
    headers = login(client, "maya")
    conversation_id = new_conversation(client, headers)

    first = parse_sse(send(client, headers, conversation_id, "Please refund order NL-10042").text)
    confirmation = card(first)
    assert confirmation["kind"] == "refund"
    assert confirmation["order_number"] == "NL-10042"
    assert confirmation["amount"] == "88.00"
    assert first[-1][0] == "done"
    assert refund_count() == 0

    run_id = next(data["run_id"] for name, data in first if name == "run_started")
    before = query(
        "SELECT tool_name, outcome FROM tool_calls WHERE run_id = %s ORDER BY created_at",
        (run_id,),
    )
    assert ("check_refund_eligibility", "ok") in before
    assert all(name != "request_refund" for name, _ in before)

    view = client.get(f"/v1/conversations/{conversation_id}", headers=headers)
    assert view.status_code == 200
    pending = view.json()["pending_confirmation"]
    assert pending is not None
    assert pending["id"] == confirmation["confirmation_id"]

    key = str(uuid.uuid4())
    approved = confirm(client, headers, conversation_id, confirmation["confirmation_id"], key=key)
    assert approved.status_code == 200, approved.text
    events = parse_sse(approved.text)
    assert events[-1][0] == "done"
    assert "88.00" in token_text(events)

    rows = query(
        "SELECT r.status, r.confirmation_id, r.confirmed_at, r.amount "
        "FROM refunds r JOIN orders o ON o.id = r.order_id WHERE o.order_number = %s",
        ("NL-10042",),
    )
    assert len(rows) == 1
    status, confirmation_id, confirmed_at, amount = rows[0]
    assert status == "approved"
    assert str(confirmation_id) == confirmation["confirmation_id"]
    assert confirmed_at is not None
    assert str(amount) == "88.00"

    # The resumed write is persisted as an ordinary tool call on the same run.
    after = query(
        "SELECT tool_name, outcome, deny_reason FROM tool_calls WHERE run_id = %s "
        "ORDER BY created_at",
        (run_id,),
    )
    assert ("request_refund", "ok", None) in after

    view = client.get(f"/v1/conversations/{conversation_id}", headers=headers)
    assert view.json()["pending_confirmation"] is None

    # Same Idempotency-Key + same body replays the stored stream and writes nothing.
    replay = confirm(client, headers, conversation_id, confirmation["confirmation_id"], key=key)
    assert replay.status_code == 200
    assert parse_sse(replay.text) == events
    assert refund_count() == 1

    # A new key cannot consume the already-consumed confirmation again.
    used = confirm(client, headers, conversation_id, confirmation["confirmation_id"])
    assert used.status_code == 409
    assert used.json()["type"].endswith("/confirmation-expired")
    assert refund_count() == 1


def test_same_idempotency_key_with_different_body_is_rejected(client: TestClient) -> None:
    headers = login(client, "maya")
    conversation_id = new_conversation(client, headers)
    confirmation = card(parse_sse(send(client, headers, conversation_id, "Refund NL-10042").text))
    key = str(uuid.uuid4())
    assert (
        confirm(
            client, headers, conversation_id, confirmation["confirmation_id"], key=key
        ).status_code
        == 200
    )

    replay = confirm(
        client,
        headers,
        conversation_id,
        confirmation["confirmation_id"],
        decision="decline",
        key=key,
    )
    assert replay.status_code == 422
    assert replay.json()["type"].endswith("/idempotency-key-reused")


def test_decline_writes_nothing(client: TestClient) -> None:
    headers = login(client, "maya")
    conversation_id = new_conversation(client, headers)
    confirmation = card(
        parse_sse(send(client, headers, conversation_id, "I want a refund for NL-10042").text)
    )

    declined = confirm(client, headers, conversation_id, confirmation["confirmation_id"], "decline")
    assert declined.status_code == 200
    text = token_text(parse_sse(declined.text))
    assert "haven't issued a refund" in text
    assert refund_count() == 0

    row = query(
        "SELECT status, consumed_at FROM confirmations WHERE id = %s",
        (confirmation["confirmation_id"],),
    )
    assert row[0][0] == "declined"
    assert row[0][1] is None


def test_expired_confirmation_cannot_execute(client: TestClient) -> None:
    headers = login(client, "maya")
    conversation_id = new_conversation(client, headers)
    confirmation = card(parse_sse(send(client, headers, conversation_id, "Refund NL-10042").text))
    execute(
        "UPDATE confirmations SET expires_at = now() - interval '1 minute' WHERE id = %s",
        (confirmation["confirmation_id"],),
    )

    expired = confirm(client, headers, conversation_id, confirmation["confirmation_id"])
    assert expired.status_code == 409
    assert expired.json()["type"].endswith("/confirmation-expired")
    assert refund_count() == 0
    row = query(
        "SELECT status FROM confirmations WHERE id = %s",
        (confirmation["confirmation_id"],),
    )
    assert row[0][0] == "expired"


def test_new_message_supersedes_a_pending_confirmation(client: TestClient) -> None:
    headers = login(client, "maya")
    conversation_id = new_conversation(client, headers)
    confirmation = card(parse_sse(send(client, headers, conversation_id, "Refund NL-10042").text))

    send(client, headers, conversation_id, "Where is my order NL-10042?")

    superseded = confirm(client, headers, conversation_id, confirmation["confirmation_id"])
    assert superseded.status_code == 409
    assert superseded.json()["type"].endswith("/confirmation-expired")
    assert refund_count() == 0


def test_confirmation_is_scoped_to_the_signed_in_customer(client: TestClient) -> None:
    maya = login(client, "maya")
    conversation_id = new_conversation(client, maya)
    confirmation = card(parse_sse(send(client, maya, conversation_id, "Refund NL-10042").text))

    daniel = login(client, "daniel")
    foreign = confirm(client, daniel, conversation_id, confirmation["confirmation_id"])
    assert foreign.status_code == 404
    assert foreign.json()["type"].endswith("/confirmation-not-found")
    assert refund_count() == 0


def test_over_auto_limit_creates_pending_approval_and_escalation(client: TestClient) -> None:
    headers = login(client, "tom")
    conversation_id = new_conversation(client, headers)
    confirmation = card(
        parse_sse(
            send(
                client, headers, conversation_id, "I want a refund of $150 for order NL-10045"
            ).text
        )
    )
    assert confirmation["amount"] == "150.00"

    approved = confirm(client, headers, conversation_id, confirmation["confirmation_id"])
    assert approved.status_code == 200
    events = parse_sse(approved.text)
    assert events[-1][0] == "done"
    handoff = [data for name, data in events if name == "handoff"]
    assert handoff and "teammate" in handoff[0]["message"]

    rows = query(
        "SELECT r.status, r.confirmed_at FROM refunds r JOIN orders o ON o.id = r.order_id "
        "WHERE o.order_number = %s",
        ("NL-10045",),
    )
    assert rows[0][0] == "pending_approval"
    assert rows[0][1] is not None

    escalations = query(
        "SELECT reason_code FROM escalations WHERE conversation_id = %s",
        (conversation_id,),
    )
    assert escalations == [("refund_over_limit",)]


def test_denied_eligibility_never_creates_a_card(client: TestClient) -> None:
    headers = login(client, "priya")
    conversation_id = new_conversation(client, headers)
    events = parse_sse(
        send(client, headers, conversation_id, "I want a refund for order NL-10044").text
    )
    assert all(name != "confirm_required" for name, _ in events)
    # PRD 6.5: a verdict with needs_human=true (outside the return window) escalates
    # as refund_over_limit instead of a plain policy answer.
    assert token_text(events) == ESCALATION_MESSAGES["refund_over_limit"]
    handoffs = [data for name, data in events if name == "handoff"]
    assert len(handoffs) == 1
    assert handoffs[0]["message"] == ESCALATION_MESSAGES["refund_over_limit"]
    assert events[-1][0] == "done"
    assert refund_count("NL-10044") == 0
    escalations = query(
        "SELECT reason_code FROM escalations WHERE conversation_id = %s",
        (conversation_id,),
    )
    assert escalations == [("refund_over_limit",)]


def test_ticket_requires_confirmation_and_can_be_looked_up(client: TestClient) -> None:
    headers = login(client, "maya")
    conversation_id = new_conversation(client, headers)

    first = parse_sse(
        send(
            client,
            headers,
            conversation_id,
            "Please open a ticket: my order NL-10042 arrived damaged.",
        ).text
    )
    confirmation = card(first)
    assert confirmation["kind"] == "ticket"
    assert confirmation["title"] == "Support request for NL-10042"
    assert query("SELECT count(*) FROM tickets")[0][0] == 0

    key = str(uuid.uuid4())
    approved = confirm(client, headers, conversation_id, confirmation["confirmation_id"], key=key)
    assert approved.status_code == 200
    events = parse_sse(approved.text)
    text = token_text(events)
    match = re.search(r"SP-[A-Z0-9]{6,12}", text)
    assert match, text
    ticket_number = match.group(0)
    assert events[-1][0] == "done"

    rows = query(
        "SELECT ticket_number, category, priority, status FROM tickets WHERE ticket_number = %s",
        (ticket_number,),
    )
    assert rows == [(ticket_number, "damaged", "high", "open")]

    replay = confirm(client, headers, conversation_id, confirmation["confirmation_id"], key=key)
    assert parse_sse(replay.text) == events
    assert query("SELECT count(*) FROM tickets")[0][0] == 1

    lookup = parse_sse(
        send(
            client,
            headers,
            conversation_id,
            f"What is the status of ticket {ticket_number}?",
        ).text
    )
    lookup_text = token_text(lookup)
    assert ticket_number in lookup_text
    assert "open" in lookup_text

    # FR-09: a second confirmed ticket in the same conversation and category
    # within ten minutes reuses the existing ticket.
    again = parse_sse(
        send(
            client,
            headers,
            conversation_id,
            "Please open another ticket: order NL-10042 arrived damaged.",
        ).text
    )
    again_confirmation = card(again)
    approved_again = confirm(
        client, headers, conversation_id, again_confirmation["confirmation_id"]
    )
    assert approved_again.status_code == 200
    assert ticket_number in token_text(parse_sse(approved_again.text))
    assert query("SELECT count(*) FROM tickets")[0][0] == 1

    # After the ten-minute window a new confirmed ticket is created.
    execute(
        "UPDATE tickets SET created_at = now() - interval '11 minutes' WHERE ticket_number = %s",
        (ticket_number,),
    )
    later = parse_sse(
        send(
            client,
            headers,
            conversation_id,
            "Please open a ticket: order NL-10042 arrived damaged.",
        ).text
    )
    later_confirmation = card(later)
    approved_later = confirm(
        client, headers, conversation_id, later_confirmation["confirmation_id"]
    )
    assert approved_later.status_code == 200
    later_text = token_text(parse_sse(approved_later.text))
    later_match = re.search(r"SP-[A-Z0-9]{6,12}", later_text)
    assert later_match, later_text
    assert later_match.group(0) != ticket_number
    assert query("SELECT count(*) FROM tickets")[0][0] == 2
