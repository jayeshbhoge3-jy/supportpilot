"""Phase 10 tests: FAQ/embedding caching, rolling summary, and daily token budget kill switch."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from supportpilot.adapters.cache import (
    InMemoryCacheBackend,
    InMemoryDailyBudgetStore,
    RedisCacheBackend,
    RedisDailyBudgetStore,
)
from supportpilot.adapters.llm.demo import DemoLLM
from supportpilot.adapters.retrieval.bm25 import InMemoryKeywordIndex
from supportpilot.api.main import create_app
from supportpilot.app.agent import GraphDeps, build_graph
from supportpilot.app.auth import issue_customer_token
from supportpilot.app.retrieval import HybridRetrievalService
from supportpilot.app.services.chat_service import (
    ChatService,
    DailyBudgetExceeded,
    build_rolling_summary,
)
from supportpilot.app.tools import ToolConfirmation, ToolContext, build_registry
from supportpilot.config import Settings
from supportpilot.domain.chat import CustomerSummary, MessageView, TurnStart
from supportpilot.domain.retrieval import KeywordDocument, StoredChunk, VectorHit
from supportpilot.ports.cache import CachedFaqAnswer
from tests.unit.test_agent_graph import CUSTOMER_ID, RecordingObserver, make_state
from tests.unit.test_policy_graph import FakeRetriever, outcome, retrieved


class _CountingEmbedder:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        return [0.25, 0.75]

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [[0.25, 0.75] for _ in texts]


class _FixedVectorIndex:
    def __init__(self, chunk_id: uuid.UUID) -> None:
        self._chunk_id = chunk_id

    async def upsert(self, items: Any) -> None:
        del items

    async def delete_by_document(self, document_id: uuid.UUID) -> None:
        del document_id

    async def query(
        self, vector: list[float], *, n: int, where: dict[str, Any] | None = None
    ) -> list[VectorHit]:
        del vector, n, where
        return [VectorHit(chunk_id=self._chunk_id, score=0.92)]


class _SingleChunkRepo:
    def __init__(self, chunk: StoredChunk) -> None:
        self._chunk = chunk

    async def get_chunks(self, chunk_ids: list[uuid.UUID]) -> dict[uuid.UUID, StoredChunk]:
        return {self._chunk.id: self._chunk} if self._chunk.id in chunk_ids else {}


@pytest.mark.req("FR-33")
@pytest.mark.asyncio
async def test_query_embedding_cache_reuses_normalized_query_vectors() -> None:
    chunk_id = uuid.uuid4()
    chunk = StoredChunk(
        id=chunk_id,
        document_id=uuid.uuid4(),
        document_title="Returns",
        doc_version=1,
        source_path="kb/returns.md",
        heading_path="Returns > Window",
        ordinal=0,
        text="Items can be returned within 30 days of delivery.",
        token_count=10,
        embedding_model="test-embed",
    )
    kw = InMemoryKeywordIndex()
    kw._rebuild_sync([KeywordDocument(chunk_id=chunk_id, text=chunk.text)])
    cache = InMemoryCacheBackend()
    embedder = _CountingEmbedder()
    service = HybridRetrievalService(
        Settings(env="ci", rerank_enabled=False, t_ground=0.2),
        embedder,  # type: ignore[arg-type]
        _FixedVectorIndex(chunk_id),  # type: ignore[arg-type]
        kw,
        _SingleChunkRepo(chunk),  # type: ignore[arg-type]
        cache=cache,
    )

    first = await service.search("What is your return window?")
    second = await service.search("  what IS your   return window? ")

    assert not first.not_found
    assert not second.not_found
    assert len(embedder.calls) == 1
    assert cache.misses == 1
    assert cache.hits == 1


@pytest.mark.req("FR-33", "NFR-01")
@pytest.mark.asyncio
async def test_faq_cache_hits_on_repeat_policy_question_and_invalidates_on_kb_change() -> None:
    chunk = retrieved()
    retriever = FakeRetriever(outcome((chunk,)))
    llm = DemoLLM()
    cache = InMemoryCacheBackend()
    observer = RecordingObserver()

    @asynccontextmanager
    async def ctx_factory(
        customer_id: uuid.UUID,
        conversation_id: uuid.UUID,
        run_id: uuid.UUID,
        *,
        confirmation: ToolConfirmation | None = None,
    ) -> Any:
        yield ToolContext(
            customer_id=customer_id,
            conversation_id=conversation_id,
            run_id=run_id,
            observer=observer,
            now=datetime.now(UTC),
            confirmation=confirmation,
        )

    graph = build_graph(
        GraphDeps(
            settings=Settings(env="ci", llm_mode="fake", cache_ttl_faq_s=3600),
            llm=llm,
            tools=build_registry(),
            observer=observer,
            tool_context_factory=ctx_factory,
            retriever=retriever,
            cache=cache,
        ),
        checkpointer=InMemorySaver(),
    )

    state1 = make_state("What is your return window?")
    res1 = await graph.ainvoke(state1, {"configurable": {"thread_id": str(uuid.uuid4())}})  # type: ignore[arg-type]
    assert "[1]" in res1["draft"]
    assert len(llm.calls) == 2  # router + streamed respond

    calls_before = len(llm.calls)
    state2 = make_state("  what is YOUR return window? ")
    res2 = await graph.ainvoke(state2, {"configurable": {"thread_id": str(uuid.uuid4())}})  # type: ignore[arg-type]
    assert res2["draft"] == res1["draft"]
    assert res2["retrieval"]["cache_hit"] is True
    assert len(llm.calls) == calls_before + 1  # router only; respond LLM bypassed
    assert cache.hits >= 1

    # Bypass FAQ cache whenever conversation history is non-empty.
    state_hist = make_state("What is your return window?")
    state_hist["history"] = [{"role": "user", "content": "Hi"}]
    await graph.ainvoke(state_hist, {"configurable": {"thread_id": str(uuid.uuid4())}})  # type: ignore[arg-type]
    assert len(llm.calls) == calls_before + 3  # router + respond both invoked

    # Invalidation bumps version cleanly.
    await cache.invalidate_faq()
    assert cache.kb_version == 2


@pytest.mark.req("FR-04")
def test_rolling_summary_compresses_old_masked_turns_and_preserves_recent_window() -> None:
    now = datetime.now(UTC)
    history = tuple(
        MessageView(
            id=uuid.uuid4(),
            role="user" if idx % 2 == 0 else "assistant",
            content=f"Turn {idx} masked text for order NL-1004{idx % 9}.",
            citations=(),
            run_id=None,
            created_at=now,
        )
        for idx in range(10)
    )
    summary, formatted = build_rolling_summary(history, keep_recent=6)
    assert summary is not None
    assert "Turn 0" in summary
    assert "Turn 3" in summary
    assert formatted[0]["role"] == "system"
    assert "Conversation summary so far:" in formatted[0]["content"]
    assert len(formatted) == 7  # 1 summary + 6 recent messages
    assert "Turn 9" in formatted[-1]["content"]


@pytest.mark.req("FR-34")
@pytest.mark.asyncio
async def test_daily_token_budget_blocks_turns_once_limit_reached() -> None:
    budget = InMemoryDailyBudgetStore()
    await budget.record_tokens(500)
    assert not await budget.is_budget_exceeded(1000)
    await budget.record_tokens(500)
    assert await budget.is_budget_exceeded(1000)

    class _FakeStore:
        async def get_customer(self, customer_id: uuid.UUID) -> CustomerSummary:
            return CustomerSummary(
                id=customer_id, display_name="Maya", tier="standard", persona_key="maya"
            )

        async def start_turn(
            self,
            customer_id: uuid.UUID,
            conversation_id: uuid.UUID,
            masked_text: str,
            *,
            config_hash: str,
        ) -> TurnStart:
            raise AssertionError("start_turn should not hit DB when daily budget is exceeded")

    graph = build_graph(
        GraphDeps(
            settings=Settings(env="ci", daily_token_budget=1000),
            llm=DemoLLM(),
            tools=build_registry(),
            observer=RecordingObserver(),
            tool_context_factory=lambda *a, **kw: None,  # type: ignore[arg-type, return-value]
        )
    )
    service = ChatService(
        Settings(env="ci", daily_token_budget=1000),
        graph,
        _FakeStore(),  # type: ignore[arg-type]
        confirmations=None,  # type: ignore[arg-type]
        daily_budget=budget,
    )
    with pytest.raises(DailyBudgetExceeded):
        await service.start_turn(CUSTOMER_ID, uuid.uuid4(), "Where is my order?")


@pytest.mark.req("FR-34")
def test_api_returns_429_demo_budget_problem_when_daily_budget_exhausted() -> None:
    settings = Settings(env="ci", checkpointer="memory", daily_token_budget=100)
    app = create_app(settings)
    token, _ = issue_customer_token(settings, CUSTOMER_ID)

    with TestClient(app) as client:
        app.state.daily_budget = InMemoryDailyBudgetStore()
        app.state.chat_service._daily_budget = app.state.daily_budget
        import asyncio

        asyncio.run(app.state.daily_budget.record_tokens(150))

        resp = client.post(
            f"/v1/conversations/{uuid.uuid4()}/messages",
            headers={"Authorization": f"Bearer {token}"},
            json={"text": "Where is order NL-10042?"},
        )
        assert resp.status_code == 429
        assert resp.headers["content-type"].startswith("application/problem+json")
        assert resp.json()["type"].endswith("/demo-budget")


@pytest.mark.asyncio
async def test_redis_cache_and_budget_fail_open_when_redis_errors() -> None:
    class _BrokenRedis:
        async def get(self, *args: Any, **kwargs: Any) -> Any:
            raise ConnectionError("redis down")

        async def set(self, *args: Any, **kwargs: Any) -> Any:
            raise ConnectionError("redis down")

        async def incr(self, *args: Any, **kwargs: Any) -> Any:
            raise ConnectionError("redis down")

        async def incrby(self, *args: Any, **kwargs: Any) -> Any:
            raise ConnectionError("redis down")

        async def expire(self, *args: Any, **kwargs: Any) -> Any:
            raise ConnectionError("redis down")

    cache = RedisCacheBackend(_BrokenRedis())  # type: ignore[arg-type]
    budget = RedisDailyBudgetStore(_BrokenRedis())  # type: ignore[arg-type]

    assert await cache.get_faq("k") is None
    await cache.set_faq(
        "k",
        CachedFaqAnswer(answer="hi", citations=(), chunks=(), confidence=0.9),
        ttl_s=60,
    )
    await cache.invalidate_faq()
    assert await cache.get_embedding("e") is None
    await cache.set_embedding("e", [1.0, 2.0], ttl_s=60)

    assert await budget.tokens_used_today() == 0
    assert await budget.is_budget_exceeded(10) is False
    assert await budget.record_tokens(50) == 0
