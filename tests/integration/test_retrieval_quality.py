"""Retrieval quality on the Northlane KB (PRD Phase 5 acceptance).

The labelled set covers 26 answerable questions with one or more acceptable source
documents. Recall@4 must stay above the Phase 5 gate, unanswerable questions must be
rejected by `T_ground`, exact policy codes must rank their document first through
BM25, and paraphrases must be answered with a dense contribution.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio

from supportpilot.adapters.db.session import create_engine, create_session_factory
from supportpilot.adapters.retrieval import (
    ChromaVectorIndex,
    DbKbStore,
    FastEmbedEmbedder,
    InMemoryKeywordIndex,
)
from supportpilot.app.retrieval import HybridRetrievalService
from supportpilot.app.retrieval.ingest import keyword_documents
from supportpilot.config import Settings, get_settings
from supportpilot.domain.retrieval import RetrievalOutcome

pytestmark = pytest.mark.integration

LABELLED: list[tuple[str, set[str]]] = [
    (
        "What is your return window?",
        {"kb/returns.md", "kb/return-window.md", "kb/returns-refunds.md"},
    ),
    (
        "Can I return final sale items?",
        {"kb/final-sale.md", "kb/returns.md", "kb/returns-refunds.md"},
    ),
    ("How much does standard shipping cost?", {"kb/shipping.md", "kb/shipping-rates.md"}),
    (
        "How long does express shipping take?",
        {"kb/shipping.md", "kb/shipping-rates.md", "kb/delivery.md"},
    ),
    ("How long is the warranty?", {"kb/warranty.md", "kb/warranty-claims.md"}),
    (
        "What is the refund limit for automatic approval?",
        {"kb/refunds.md", "kb/returns.md", "kb/returns-refunds.md"},
    ),
    ("When will my refund show up on my card?", {"kb/refunds.md", "kb/refund-timeline.md"}),
    ("Can I cancel my order before it ships?", {"kb/cancellations.md"}),
    ("How do I use a promo code?", {"kb/promo-codes.md"}),
    ("What payment methods do you accept?", {"kb/payments.md"}),
    ("How long does a carrier trace take?", {"kb/tracking.md", "kb/missing-packages.md"}),
    ("What does delivered status mean?", {"kb/order-status.md"}),
    ("Are gift cards refundable?", {"kb/gift-cards.md", "kb/returns-refunds.md"}),
    ("How do I change the shipping address on my order?", {"kb/delivery.md"}),
    (
        "My package says delivered but it never arrived. What should I do?",
        {"kb/missing-packages.md", "kb/tracking.md"},
    ),
    ("What happens if my card is declined?", {"kb/card-declined.md"}),
    ("How long are support chat transcripts kept?", {"kb/privacy.md"}),
    (
        "Do you cover accidental water damage?",
        {"kb/warranty.md", "kb/warranty-claims.md", "kb/product-care.md"},
    ),
    (
        "Can I get a replacement if my item arrives broken?",
        {"kb/damaged-items.md", "kb/refunds.md", "kb/warranty.md"},
    ),
    ("How do I earn loyalty points?", {"kb/loyalty-program.md"}),
    ("How do I contact a person?", {"kb/contact-support.md"}),
    ("Can I exchange a gift card?", {"kb/exchanges.md", "kb/gift-cards.md"}),
    (
        "I changed my mind about a purchase, how long do I have to send it back?",
        {"kb/returns.md", "kb/return-window.md", "kb/returns-refunds.md"},
    ),
    (
        "My headphones stopped working after six months, is that covered?",
        {"kb/warranty.md", "kb/warranty-claims.md"},
    ),
    (
        "What is the return window for items I bought?",
        {"kb/returns.md", "kb/return-window.md", "kb/returns-refunds.md"},
    ),
    (
        "How many days after delivery can I ask for my money back?",
        {"kb/returns.md", "kb/return-window.md", "kb/returns-refunds.md"},
    ),
]

UNANSWERABLE = [
    "What is the weather in Paris?",
    "Do you offer pet insurance?",
    "Can I pay with Bitcoin?",
    "What is your cryptocurrency policy?",
    "Do you ship to Mars?",
    "Who won the football game yesterday?",
    "Do you deliver to Antarctica?",
    "Can I pay with gold bars?",
    "Do you rent laptops?",
    "What is your student discount?",
    "What is the capital of France?",
]


class RetrievalHarness:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.engine = create_engine(settings)
        self.store = DbKbStore(create_session_factory(self.engine))
        self.embedder = FastEmbedEmbedder(settings.embed_model)
        self.vector = ChromaVectorIndex(settings.chroma_url)
        self.keyword = InMemoryKeywordIndex()
        self.service: HybridRetrievalService | None = None

    async def start(self) -> None:
        chunks = await self.store.list_active_chunks()
        assert chunks, "the Northlane KB must be ingested before integration tests run"
        await self.keyword.rebuild(keyword_documents(chunks))
        self.service = HybridRetrievalService(
            self.settings,
            self.embedder,
            self.vector,
            self.keyword,
            self.store,
        )

    async def close(self) -> None:
        await self.engine.dispose()

    def require_service(self) -> HybridRetrievalService:
        assert self.service is not None
        return self.service


@pytest_asyncio.fixture
async def retrieval() -> AsyncIterator[RetrievalHarness]:
    harness = RetrievalHarness(get_settings())
    await harness.start()
    try:
        yield harness
    finally:
        await harness.close()


def _recall_and_mrr(outcomes: list[RetrievalOutcome]) -> tuple[float, float]:
    hits = 0
    reciprocal_rank = 0.0
    for outcome, (_, expected) in zip(outcomes, LABELLED, strict=True):
        sources = [hit.source_path for hit in outcome.hits]
        rank = next(
            (index for index, source in enumerate(sources, start=1) if source in expected),
            None,
        )
        if rank is not None:
            hits += 1
            reciprocal_rank += 1.0 / rank
    return hits / len(LABELLED), reciprocal_rank / len(LABELLED)


async def test_labelled_set_recall_at_4_and_mrr(retrieval: RetrievalHarness) -> None:
    service = retrieval.require_service()
    outcomes: list[RetrievalOutcome] = []
    misses: list[tuple[str, list[str]]] = []

    for query, expected in LABELLED:
        outcome = await service.search(query)
        outcomes.append(outcome)
        sources = [hit.source_path for hit in outcome.hits]
        if not any(source in expected for source in sources):
            misses.append((query, sources))

    recall, mrr = _recall_and_mrr(outcomes)

    assert recall >= 0.92, f"recall@4 dropped to {recall:.3f}; misses={misses}"
    assert mrr >= 0.85, f"MRR dropped to {mrr:.3f}; misses={misses}"
    assert not misses
    for outcome in outcomes:
        assert outcome.not_found is False
        assert outcome.degraded is False
        assert outcome.dense_count > 0
        assert 1 <= len(outcome.hits) <= 4
        scores = [hit.score for hit in outcome.hits]
        assert scores == sorted(scores, reverse=True)
        assert scores[0] >= retrieval.settings.t_ground


async def test_unanswerable_questions_are_rejected(
    retrieval: RetrievalHarness,
) -> None:
    service = retrieval.require_service()
    for query in UNANSWERABLE:
        outcome = await service.search(query)
        assert outcome.not_found is True, query
        assert outcome.hits == (), query
        assert outcome.best_score < retrieval.settings.t_ground, query


async def test_exact_policy_code_ranks_the_matching_document(
    retrieval: RetrievalHarness,
) -> None:
    service = retrieval.require_service()
    cases = [
        ("POL-RET-30", "kb/returns.md"),
        ("POL-SHIP-05", "kb/shipping.md"),
    ]

    for code, expected_source in cases:
        outcome = await service.search(code)
        assert outcome.not_found is False
        assert outcome.hits
        top = outcome.hits[0]
        assert top.source_path == expected_source
        assert code in top.text
        assert top.keyword_score is not None and top.keyword_score > 0

        keyword_hits = await retrieval.keyword.search(code, n=5)
        assert keyword_hits
        keyword_chunks = await retrieval.store.get_chunks([hit.chunk_id for hit in keyword_hits])
        assert keyword_chunks[keyword_hits[0].chunk_id].source_path == expected_source


async def test_paraphrase_gets_a_dense_contribution(
    retrieval: RetrievalHarness,
) -> None:
    service = retrieval.require_service()
    outcome = await service.search("How quickly will my parcel arrive?")

    assert outcome.not_found is False
    assert outcome.degraded is False
    assert outcome.dense_count > 0
    top = outcome.hits[0]
    assert top.source_path == "kb/delivery.md"
    assert top.dense_score is not None and top.dense_score > 0.5
    # The winning chunk is found by meaning; BM25 contributes nothing to it.
    assert top.keyword_score is None
    assert top.fused_score > 0


async def test_follow_up_is_rewritten_before_retrieval(
    retrieval: RetrievalHarness,
) -> None:
    service = retrieval.require_service()
    outcome = await service.search(
        "Can I return it?",
        history=["What is your return window?"],
    )

    assert outcome.rewritten is True
    assert outcome.rewrite_skipped is False
    assert outcome.used_query == "What is your return window? Can I return it?"
    assert outcome.not_found is False
    assert {hit.source_path for hit in outcome.hits} & {
        "kb/returns.md",
        "kb/return-window.md",
        "kb/returns-refunds.md",
    }
    assert all(isinstance(hit.chunk_id, uuid.UUID) for hit in outcome.hits)
