"""Langfuse sink, sampling, replay, masking and failure isolation (PRD Phase 8, 11.1)."""

from __future__ import annotations

import hashlib
import json
import random
import uuid
from contextlib import contextmanager
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from supportpilot.adapters.tracing import langfuse_sink
from supportpilot.adapters.tracing.langfuse_sink import (
    ROOT_NAME,
    LangfuseSink,
    build_tracer,
)
from supportpilot.app.security.payload import MAX_TRACE_PAYLOAD_BYTES, bounded_masked_payload
from supportpilot.config import Settings
from supportpilot.domain.tracing import GenerationUsage, TraceContext
from supportpilot.ports.tracing import NoopTracer

RUN_ID = uuid.UUID("8f3a1c1e-1111-4222-8333-444455556666")
CONVERSATION_ID = uuid.UUID("6f1c2b1e-1111-4222-8333-444455556666")
CUSTOMER_ID = uuid.UUID("11111111-1111-4111-8111-111111111111")


def context(run_id: uuid.UUID = RUN_ID) -> TraceContext:
    return TraceContext(
        run_id=run_id,
        conversation_id=CONVERSATION_ID,
        customer_id=CUSTOMER_ID,
        config_hash="a91f0c1234567890",
        prompt_version="classify.v2.txt,agent.v2.txt,respond.v3.txt",
        metadata={"env": "ci"},
    )


def customer_hash() -> str:
    return hashlib.sha256(f"customer:{CUSTOMER_ID}".encode()).hexdigest()[:32]


class FakeObservation:
    def __init__(
        self,
        *,
        name: str,
        as_type: str | None = None,
        metadata: dict[str, Any] | None = None,
        model: str | None = None,
        parent: FakeObservation | None = None,
        trace_context: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.as_type = as_type
        self.metadata = metadata
        self.model = model
        self.parent = parent
        self.trace_context = trace_context
        self.children: list[FakeObservation] = []
        self.updates: list[dict[str, Any]] = []
        self.ended = False

    def start_observation(self, **kwargs: Any) -> FakeObservation:
        child = FakeObservation(parent=self, **kwargs)
        self.children.append(child)
        if child.trace_context is None and self.trace_context is not None:
            child.trace_context = self.trace_context
        return child

    def update(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)

    def end(self) -> None:
        self.ended = True


class FakeLangfuse:
    def __init__(self) -> None:
        self.roots: list[FakeObservation] = []
        self.seeds: list[str] = []
        self.flushed = 0
        self.shut_down = 0

    def create_trace_id(self, *, seed: str | None = None) -> str:
        self.seeds.append(str(seed))
        digest = hashlib.sha256(str(seed).encode()).hexdigest()[:32]
        return digest

    def start_observation(self, **kwargs: Any) -> FakeObservation:
        root = FakeObservation(**kwargs)
        self.roots.append(root)
        return root

    def flush(self) -> None:
        self.flushed += 1

    def shutdown(self) -> None:
        self.shut_down += 1

    def all_observations(self) -> list[FakeObservation]:
        found: list[FakeObservation] = []

        def walk(item: FakeObservation) -> None:
            found.append(item)
            for child in item.children:
                walk(child)

        for root in self.roots:
            walk(root)
        return found

    def blob(self) -> str:
        data = [
            {
                "name": item.name,
                "as_type": item.as_type,
                "metadata": item.metadata,
                "model": item.model,
                "updates": item.updates,
                "ended": item.ended,
            }
            for item in self.all_observations()
        ]
        return json.dumps(data, default=str)


class ExplodingClient:
    def create_trace_id(self, **_: Any) -> str:
        raise RuntimeError("langfuse create failed")

    def start_observation(self, **_: Any) -> Any:
        raise RuntimeError("langfuse start failed")

    def flush(self) -> None:
        raise RuntimeError("langfuse flush failed")

    def shutdown(self) -> None:
        raise RuntimeError("langfuse shutdown failed")


@pytest.fixture
def captured_attributes(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    captured: list[dict[str, Any]] = []

    @contextmanager
    def fake_propagate_attributes(**kwargs: Any) -> Any:
        captured.append(kwargs)
        yield

    monkeypatch.setattr(langfuse_sink, "propagate_attributes", fake_propagate_attributes)
    return captured


@pytest.mark.req("FR-28")
def test_sampled_trace_has_root_metadata_session_and_hashed_user(
    captured_attributes: list[dict[str, Any]],
) -> None:
    client = FakeLangfuse()
    sink = LangfuseSink(client, sample_rate=1.0)

    trace_id = sink.start_trace(context())

    assert trace_id == client.roots[0].trace_context["trace_id"]
    assert len(client.roots) == 1
    root = client.roots[0]
    assert root.name == ROOT_NAME
    assert root.as_type == "span"
    assert root.metadata["run_id"] == str(RUN_ID)
    assert root.metadata["config_hash"] == "a91f0c1234567890"
    assert root.metadata["prompt_version"].startswith("classify.v2.txt")
    assert root.metadata["customer_id_hash"] == customer_hash()
    assert root.metadata["env"] == "ci"

    attrs = captured_attributes[0]
    assert attrs["user_id"] == customer_hash()
    assert attrs["session_id"] == str(CONVERSATION_ID)
    assert attrs["trace_name"] == ROOT_NAME
    assert attrs["metadata"]["config_hash"] == "a91f0c1234567890"
    assert attrs["metadata"]["prompt_version"].startswith("classify.v2.txt")
    assert attrs["metadata"]["run_id"] == str(RUN_ID)


def test_spans_nest_and_generation_records_usage_cost_and_masked_payloads(
    captured_attributes: list[dict[str, Any]],
) -> None:
    del captured_attributes
    client = FakeLangfuse()
    sink = LangfuseSink(client, sample_rate=1.0)
    trace_id = sink.start_trace(context())
    assert trace_id is not None
    root = client.roots[0]

    node_span = sink.span(
        RUN_ID,
        "node.classify",
        metadata={"node": "classify", "note": "email maya@example.com"},
    )
    generation = sink.generation(
        RUN_ID,
        "llm.classify",
        model="fake-router",
        metadata={"prompt": "classify.v2.txt", "phone": "+1 415 555 0100"},
    )
    generation.update(
        output={"content": "contact maya@example.com or +1 415 555 0100"},
        metadata={"raw_email": "maya@example.com"},
        usage=GenerationUsage(
            prompt_tokens=120,
            completion_tokens=30,
            cost_usd_shadow=Decimal("0.002100"),
            provider="fake",
            model="fake-router",
        ),
    )
    generation.end()
    node_span.update(
        output={"text": "card 4111 1111 1111 1111"},
        metadata={"duration_ms": 420},
    )
    node_span.end()

    assert [child.name for child in root.children] == ["node.classify"]
    node_obs = root.children[0]
    assert [child.name for child in node_obs.children] == ["llm.classify"]
    gen_obs = node_obs.children[0]
    assert gen_obs.as_type == "generation"
    assert gen_obs.model == "fake-router"
    gen_update = gen_obs.updates[0]
    assert gen_update["usage_details"] == {"input": 120, "output": 30, "total": 150}
    assert gen_update["cost_details"] == {"total": 0.0021}
    assert node_obs.ended and gen_obs.ended

    returned = sink.finish_trace(
        RUN_ID,
        status="completed",
        escalated=False,
        metadata={"status": "completed", "contact": "maya@example.com"},
        output={"assistant": "Emailed maya@example.com"},
    )
    assert returned == trace_id
    assert root.ended
    final = root.updates[-1]
    assert final["metadata"]["status"] == "completed"

    blob = client.blob()
    for raw in ("maya@example.com", "415 555 0100", "4111 1111 1111 1111"):
        assert raw not in blob
    assert "email" not in blob or "EMAIL" in blob


def test_unsampled_run_buffers_and_replays_when_escalated() -> None:
    client = FakeLangfuse()
    sink = LangfuseSink(client, sample_rate=0.0)
    run_id = RUN_ID

    assert sink.start_trace(context(run_id)) is None
    assert client.roots == []
    step = sink.span(run_id, "node.retrieve", metadata={"node": "retrieve"})
    gen = sink.generation(run_id, "llm.respond", model="demo")
    gen.update(
        output="I found your order.",
        usage=GenerationUsage(
            prompt_tokens=10, completion_tokens=5, cost_usd_shadow=Decimal("0.001")
        ),
        metadata={"step": "respond"},
    )
    gen.end()
    step.update(output={"best_score": 0.9})
    step.end()
    second = sink.span(run_id, "node.verify", metadata={"node": "verify"})
    second.update(output={"passed": True})
    second.end()

    trace_id = sink.finish_trace(
        run_id,
        status="escalated",
        escalated=True,
        metadata={"status": "escalated"},
        output={"status": "escalated"},
    )

    assert trace_id is not None and len(trace_id) == 32
    assert len(client.roots) == 1
    root = client.roots[0]
    assert root.ended
    assert [child.name for child in root.children] == ["node.retrieve", "node.verify"]
    retrieve = root.children[0]
    assert retrieve.ended
    assert retrieve.children[0].name == "llm.respond"
    assert retrieve.children[0].ended
    gen_update = retrieve.children[0].updates[0]
    assert gen_update["usage_details"] == {"input": 10, "output": 5, "total": 15}
    assert gen_update["cost_details"] == {"total": 0.001}
    assert root.children[1].updates[0]["output"] == {"passed": True}


@pytest.mark.parametrize(
    ("status", "escalated"),
    [
        ("escalated", False),
        ("failed", False),
        ("blocked", False),
        ("completed", True),
    ],
)
def test_always_traced_statuses_replay_when_unsampled(status: str, escalated: bool) -> None:
    client = FakeLangfuse()
    sink = LangfuseSink(client, sample_rate=0.0)
    assert sink.start_trace(context()) is None
    span = sink.span(RUN_ID, "node.classify")
    span.end()
    trace_id = sink.finish_trace(RUN_ID, status=status, escalated=escalated)
    assert trace_id is not None
    assert len(client.roots) == 1
    assert client.roots[0].ended
    root_update = client.roots[0].updates[-1]
    assert root_update["metadata"]["status"] == status
    assert root_update["metadata"]["escalated"] is escalated


def test_unsampled_completed_run_is_dropped_without_sdk_calls() -> None:
    client = FakeLangfuse()
    sink = LangfuseSink(client, sample_rate=0.0)
    assert sink.start_trace(context()) is None
    span = sink.span(RUN_ID, "node.retrieve")
    span.update(output={"passed": True})
    span.end()
    assert sink.finish_trace(RUN_ID, status="completed", escalated=False) is None
    assert client.roots == []
    assert client.all_observations() == []


def test_sampling_rate_uses_injected_rng() -> None:
    client = FakeLangfuse()
    always = LangfuseSink(client, sample_rate=1.0, rng=random.Random(1))  # noqa: S311
    never = LangfuseSink(client, sample_rate=0.0, rng=random.Random(1))  # noqa: S311
    assert always.start_trace(context(uuid.uuid4())) is not None
    assert never.start_trace(context(uuid.uuid4())) is None
    half = LangfuseSink(client, sample_rate=0.5, rng=random.Random(7))  # noqa: S311
    outcomes = [half.start_trace(context(uuid.uuid4())) is not None for _ in range(20)]
    assert any(outcomes) and not all(outcomes)


async def test_langfuse_failures_never_escape_or_block_the_caller() -> None:
    sink = LangfuseSink(ExplodingClient(), sample_rate=1.0)
    assert sink.start_trace(context()) is None

    span = sink.span(RUN_ID, "node.classify")
    span.update(output={"a": 1}, metadata={"b": 2}, level="ERROR")
    span.end()
    gen = sink.generation(RUN_ID, "llm.classify", model="m")
    gen.update(output="x", usage=GenerationUsage(prompt_tokens=1, completion_tokens=1))
    gen.end()
    assert sink.finish_trace(RUN_ID, status="failed", escalated=False) is None
    await sink.aflush()
    await sink.aclose()


async def test_flush_and_close_run_in_thread_and_swallow_errors() -> None:
    client = FakeLangfuse()
    sink = LangfuseSink(client, sample_rate=1.0)
    await sink.aflush()
    await sink.aclose()
    assert client.flushed == 1
    assert client.shut_down == 1

    broken = LangfuseSink(ExplodingClient(), sample_rate=1.0)
    await broken.aflush()
    await broken.aclose()


def test_build_tracer_uses_noop_without_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    assert isinstance(build_tracer(Settings(env="ci")), NoopTracer)

    def explode(**_: Any) -> Any:
        raise RuntimeError("cannot init")

    monkeypatch.setattr(langfuse_sink, "Langfuse", explode)
    settings = Settings(
        env="ci",
        langfuse_public_key="pk-test",
        langfuse_secret_key="sk-test",  # noqa: S106 - test value
    )
    assert isinstance(build_tracer(settings), NoopTracer)


def test_build_tracer_configures_langfuse_when_credentials_exist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[dict[str, Any]] = []

    def fake_langfuse(**kwargs: Any) -> FakeLangfuse:
        created.append(kwargs)
        return FakeLangfuse()

    monkeypatch.setattr(langfuse_sink, "Langfuse", fake_langfuse)
    settings = Settings(
        env="ci",
        langfuse_public_key="pk-test",
        langfuse_secret_key="sk-test",  # noqa: S106 - test value
        langfuse_host="https://langfuse.example.com",
        trace_sample_rate=0.3,
    )
    tracer = build_tracer(settings)
    assert isinstance(tracer, LangfuseSink)
    assert created[0]["public_key"] == "pk-test"
    assert created[0]["secret_key"] == settings.langfuse_secret_key.get_secret_value()
    assert created[0]["host"] == "https://langfuse.example.com"


def test_trace_sample_rate_is_validated() -> None:
    for value in (0.0, 0.3, 1.0):
        assert Settings(env="ci", trace_sample_rate=value).trace_sample_rate == value
    for value in (-0.1, 1.1):
        with pytest.raises(ValidationError, match="TRACE_SAMPLE_RATE"):
            Settings(env="ci", trace_sample_rate=value)


def test_payloads_are_masked_and_capped_before_reaching_langfuse(
    captured_attributes: list[dict[str, Any]],
) -> None:
    del captured_attributes
    huge: dict[str, Any] = {
        f"field_{index}": "maya@example.com " + ("x" * 400) for index in range(60)
    }
    bounded = bounded_masked_payload(huge)
    assert len(json.dumps(bounded, default=str).encode("utf-8")) <= MAX_TRACE_PAYLOAD_BYTES
    assert "maya@example.com" not in json.dumps(bounded, default=str)

    client = FakeLangfuse()
    sink = LangfuseSink(client, sample_rate=1.0)
    trace_id = sink.start_trace(context())
    assert trace_id is not None
    span = sink.span(RUN_ID, "node.retrieve", metadata=huge)
    span.end()
    sink.finish_trace(RUN_ID, status="completed", escalated=False)
    blob = client.blob()
    assert "maya@example.com" not in blob
    assert len(blob) < 40_000
