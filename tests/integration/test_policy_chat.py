"""Grounded policy chat end-to-end (PRD Phase 5, FR-16).

Prerequisites: docker compose up -d && alembic upgrade head && make seed && make ingest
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

from supportpilot.adapters.llm.fake import FakeLLM, FakeTurn
from supportpilot.api.main import create_app
from supportpilot.app.agent.nodes import ESCALATION_MESSAGES, NOT_FOUND_MESSAGE
from supportpilot.config import Settings, get_settings
from supportpilot.domain.llm import Tier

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


def citation_data(events: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    return [data for name, data in events if name == "citation"]


def test_policy_answer_streams_citations_and_persists_them(client: TestClient) -> None:
    headers = login(client, "maya")
    conversation_id = new_conversation(client, headers)

    response = send(client, headers, conversation_id, "How long is the return window?")
    events = parse_sse(response.text)
    names = [name for name, _ in events]

    assert names[0] == "run_started"
    assert names[-1] == "done"
    assert "error" not in names
    assert "handoff" not in names
    assert "citation" in names
    answer = token_text(events)
    assert "[1]" in answer
    assert "30 days" in answer

    citations = citation_data(events)
    assert citations
    assert [citation["n"] for citation in citations] == list(range(1, len(citations) + 1))
    for citation in citations:
        assert set(citation) == {"n", "chunk_id", "title", "heading_path"}
        assert isinstance(citation["n"], int) and citation["n"] >= 1
        assert uuid.UUID(citation["chunk_id"])
        assert citation["title"]
        assert citation["heading_path"]

    last_token = max(index for index, name in enumerate(names) if name == "token")
    first_citation = names.index("citation")
    assert first_citation > last_token

    run_id = uuid.UUID(dict(events)["done"]["run_id"])
    detail = client.get(f"/v1/conversations/{conversation_id}", headers=headers)
    assert detail.status_code == 200
    messages = detail.json()["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert messages[0]["citations"] == []
    assert messages[1]["content"] == answer
    assert messages[1]["run_id"] == str(run_id)
    assert messages[1]["citations"] == citations

    run = query("SELECT status, intent, escalated FROM agent_runs WHERE id = %s", (run_id,))
    assert run == [("completed", "policy_question", False)]
    verify = query(
        "SELECT payload FROM agent_steps WHERE run_id = %s AND node = 'verify'",
        (run_id,),
    )
    assert verify
    assert verify[0][0]["passed"] is True
    assert verify[0][0]["citations"] == [citation["n"] for citation in citations]

    first = citations[0]
    drawer = client.get(f"/v1/kb/chunks/{first['chunk_id']}", headers=headers)
    assert drawer.status_code == 200, drawer.text
    body = drawer.json()
    assert body["chunk_id"] == first["chunk_id"]
    assert body["title"] == first["title"]
    assert body["heading_path"] == first["heading_path"]
    assert body["source_path"].startswith("kb/")
    assert body["doc_version"] >= 1
    assert body["text"]


def test_kb_chunk_endpoint_requires_auth_and_rejects_unknown_ids(
    client: TestClient,
) -> None:
    headers = login(client, "maya")

    missing = client.get(f"/v1/kb/chunks/{uuid.uuid4()}")
    assert missing.status_code == 401
    assert missing.headers["content-type"].startswith("application/problem+json")

    unknown = client.get(f"/v1/kb/chunks/{uuid.uuid4()}", headers=headers)
    assert unknown.status_code == 404
    assert unknown.json()["type"].endswith("/chunk-not-found")


def test_archived_chunk_is_not_exposed(client: TestClient) -> None:
    headers = login(client, "maya")
    document_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    source_path = f"kb-test/{uuid.uuid4().hex}/archived.md"
    execute(
        "INSERT INTO kb_documents "
        "(id, source_path, title, version, content_hash, status) "
        "VALUES (%s, %s, %s, 1, %s, 'archived')",
        (document_id, source_path, "Archived Policy", "0" * 64),
    )
    execute(
        "INSERT INTO kb_chunks "
        "(id, document_id, ordinal, heading_path, text, token_count, embedding_model) "
        "VALUES (%s, %s, 0, %s, %s, 4, 'test')",
        (chunk_id, document_id, "Archived Policy", "Old text that must not leak."),
    )
    try:
        response = client.get(f"/v1/kb/chunks/{chunk_id}", headers=headers)
        assert response.status_code == 404
        assert response.json()["type"].endswith("/chunk-not-found")
    finally:
        execute("DELETE FROM kb_documents WHERE id = %s", (document_id,))


def test_unanswerable_policy_question_uses_canonical_not_found(
    client: TestClient,
) -> None:
    headers = login(client, "maya")
    conversation_id = new_conversation(client, headers)

    response = send(client, headers, conversation_id, "Do you offer pet insurance?")
    events = parse_sse(response.text)
    names = [name for name, _ in events]

    assert names[0] == "run_started"
    assert names[-1] == "done"
    # Phase 6: an unanswered policy question escalates as low_confidence while the
    # customer still sees the canonical not-found message and no invalid citations.
    assert "handoff" in names
    assert names.index("handoff") < names.index("done")
    assert "citation" not in names
    assert token_text(events) == NOT_FOUND_MESSAGE
    assert citation_data(events) == []

    run_id = uuid.UUID(dict(events)["done"]["run_id"])
    run = query("SELECT status, intent, escalated FROM agent_runs WHERE id = %s", (run_id,))
    assert run == [("escalated", "policy_question", True)]
    verify = query(
        "SELECT payload FROM agent_steps WHERE run_id = %s AND node = 'verify'",
        (run_id,),
    )
    assert verify[0][0]["passed"] is False
    assert verify[0][0]["reasons"] == ["not_found"]
    assert verify[0][0]["escalation_reason"] == "low_confidence"

    escalations = query(
        "SELECT id, reason_code, status, summary FROM escalations WHERE run_id = %s",
        (run_id,),
    )
    assert len(escalations) == 1
    escalation_id, reason_code, escalation_status, summary = escalations[0]
    assert (reason_code, escalation_status) == ("low_confidence", "open")
    summary_lines = summary.splitlines()
    assert len(summary_lines) == 5
    assert summary_lines[0] == "Wanted: Do you offer pet insurance?"
    assert summary_lines[2] == f"Unresolved: low confidence (run {run_id})"
    assert summary_lines[4] == "Reason: low_confidence"

    handoff = dict(events)["handoff"]
    assert handoff["escalation_id"] == str(escalation_id)
    assert handoff["message"] == NOT_FOUND_MESSAGE
    assert handoff["created_at"]

    detail = client.get(f"/v1/conversations/{conversation_id}", headers=headers)
    assert detail.json()["status"] == "escalated"
    assistant = detail.json()["messages"][-1]
    assert assistant["role"] == "assistant"
    assert assistant["content"] == NOT_FOUND_MESSAGE
    assert assistant["citations"] == []


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("Returns are accepted within 30 days of delivery [9].", "unknown_citation"),
        ("Returns are accepted within 30 days of delivery.", "missing_citations"),
    ],
)
def test_invalid_or_missing_citations_escalate_without_leaking_the_draft(
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
    reason: str,
) -> None:
    fake = FakeLLM(
        {
            Tier.ROUTER: [
                FakeTurn(
                    content=json.dumps(
                        {
                            "intent": "policy_question",
                            "confidence": 0.9,
                            "sentiment": "neutral",
                        }
                    )
                )
            ],
            Tier.AGENT: [FakeTurn(content=answer)],
        }
    )
    monkeypatch.setattr("supportpilot.api.main.build_llm", lambda settings, redis=None: fake)

    app = create_app(Settings(env="ci"))
    with TestClient(app) as client:
        headers = login(client, "maya")
        conversation_id = new_conversation(client, headers)
        response = send(client, headers, conversation_id, "What is your return window?")
        events = parse_sse(response.text)
        names = [name for name, _ in events]

        assert names[0] == "run_started"
        assert names[-1] == "done"
        assert "citation" not in names
        assert "handoff" in names
        assert names.index("handoff") < names.index("done")
        assert token_text(events) == ESCALATION_MESSAGES["low_confidence"]
        assert "30 days" not in token_text(events)

        run_id = uuid.UUID(dict(events)["done"]["run_id"])
        run = query("SELECT status, intent, escalated FROM agent_runs WHERE id = %s", (run_id,))
        assert run == [("escalated", "policy_question", True)]
        escalation = query(
            "SELECT reason_code, status FROM escalations WHERE run_id = %s", (run_id,)
        )
        assert escalation == [("low_confidence", "open")]
        verify = query(
            "SELECT payload FROM agent_steps WHERE run_id = %s AND node = 'verify' "
            "ORDER BY ordinal DESC LIMIT 1",
            (run_id,),
        )
        assert verify[0][0]["passed"] is False
        assert verify[0][0]["reasons"] == [reason]
        assert verify[0][0]["escalation_reason"] == "low_confidence"

        detail = client.get(f"/v1/conversations/{conversation_id}", headers=headers)
        assistant = detail.json()["messages"][-1]
        assert assistant["content"] == ESCALATION_MESSAGES["low_confidence"]
        assert assistant["citations"] == []


def test_policy_budget_escalation_streams_its_message_once() -> None:
    app = create_app(Settings(env="ci", turn_token_budget=1))
    with TestClient(app) as client:
        headers = login(client, "maya")
        conversation_id = new_conversation(client, headers)
        response = send(client, headers, conversation_id, "What is your return window?")
        events = parse_sse(response.text)
        names = [name for name, _ in events]
        message = ESCALATION_MESSAGES["budget_exceeded"]

        assert names[0] == "run_started"
        assert names[-1] == "done"
        assert "citation" not in names
        assert "handoff" in names
        assert token_text(events) == message
        assert token_text(events).count(message) == 1

        run_id = uuid.UUID(dict(events)["done"]["run_id"])
        run = query("SELECT status, intent, escalated FROM agent_runs WHERE id = %s", (run_id,))
        assert run == [("escalated", "policy_question", True)]
        escalation = query("SELECT reason_code FROM escalations WHERE run_id = %s", (run_id,))
        assert escalation == [("budget_exceeded",)]

        detail = client.get(f"/v1/conversations/{conversation_id}", headers=headers)
        assistant = detail.json()["messages"][-1]
        assert assistant["content"] == message
        assert assistant["citations"] == []
