"""Smoke tests for the E1 reranking ablation harness (PRD Phase 6)."""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from evals import rerank_ablation
from evals.datasets import LABELLED, UNANSWERABLE
from supportpilot.app.retrieval import HybridRetrievalService
from supportpilot.config import Settings
from supportpilot.domain.retrieval import VectorHit
from tests.unit.test_retrieval_service import (
    CHUNK_A,
    CHUNK_B,
    FakeEmbedder,
    FakeKbStore,
    FakeKeywordIndex,
    FakeVectorIndex,
    stored,
)

LABELLED_SMALL: list[tuple[str, set[str]]] = [
    ("What is the return window?", {"kb/returns.md"}),
    ("How much does standard shipping cost?", {"kb/shipping.md"}),
]
UNANSWERABLE_SMALL = ["Do you offer pet insurance?"]


def make_store() -> FakeKbStore:
    return FakeKbStore(
        chunks={
            CHUNK_A: stored(
                CHUNK_A,
                title="Returns",
                heading="Returns > Window",
                text="Returns are accepted within 30 days of delivery.",
                source_path="kb/returns.md",
            ),
            CHUNK_B: stored(
                CHUNK_B,
                title="Shipping",
                heading="Shipping > Times",
                text="Shipping takes five days.",
                source_path="kb/shipping.md",
            ),
        }
    )


class QueryAwareEmbedder(FakeEmbedder):
    async def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        lowered = text.lower()
        if "return" in lowered or "shipping" in lowered:
            return [0.9, 0.0]
        return [0.2, 0.0]


class QueryAwareVector(FakeVectorIndex):
    async def query(
        self,
        embedding: Sequence[float],
        *,
        n: int,
        where: dict[str, object] | None = None,
    ) -> list[VectorHit]:
        self.queries.append((list(embedding), n))
        if embedding[0] > 0.5:
            return [
                VectorHit(chunk_id=CHUNK_A, score=0.85),
                VectorHit(chunk_id=CHUNK_B, score=0.74),
            ][:n]
        return [
            VectorHit(chunk_id=CHUNK_A, score=0.55),
            VectorHit(chunk_id=CHUNK_B, score=0.51),
        ][:n]


class RelevanceReranker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    async def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append((query, list(texts)))
        lowered = query.lower()
        scores: list[float] = []
        for text in texts:
            lowered_text = text.lower()
            relevant = ("return" in lowered and "returns are accepted" in lowered_text) or (
                "shipping" in lowered and "shipping takes" in lowered_text
            )
            scores.append(5.0 if relevant else -9.0)
        return scores


def make_service(
    settings: Settings,
    *,
    store: FakeKbStore,
    reranker: Any,
) -> HybridRetrievalService:
    return HybridRetrievalService(
        settings,
        QueryAwareEmbedder(),
        QueryAwareVector(),
        FakeKeywordIndex(),
        store,
        reranker=reranker,
    )


async def test_ablation_toggles_only_by_rerank_enabled() -> None:
    store = make_store()
    reranker = RelevanceReranker()
    base = Settings(env="ci", final_k=4, t_ground=0.5, t_ground_rerank=-6.5)

    off_service = make_service(
        base.model_copy(update={"rerank_enabled": False}), store=store, reranker=reranker
    )
    on_service = make_service(
        base.model_copy(update={"rerank_enabled": True}), store=store, reranker=reranker
    )

    off = await rerank_ablation.evaluate_mode(
        off_service, labelled=LABELLED_SMALL, unanswerable=UNANSWERABLE_SMALL
    )
    assert reranker.calls == []

    on = await rerank_ablation.evaluate_mode(
        on_service, labelled=LABELLED_SMALL, unanswerable=UNANSWERABLE_SMALL
    )
    assert len(reranker.calls) == 3

    # Rerank off: return question ranks returns first, shipping question ranks returns
    # first on dense similarity alone (rank 2 for shipping).
    assert off["answerable"]["recall_at_4"] == 1.0
    assert off["answerable"]["mrr"] == 0.75
    assert off["answerable"]["reranked_queries"] == 0
    assert off["unanswerable"]["rejected"] == 1
    assert off["unanswerable"]["rejection_rate"] == 1.0

    # Rerank on: the cross-encoder puts both acceptable documents at rank 1 and still
    # rejects the unanswerable question via T_ground_rerank.
    assert on["answerable"]["recall_at_4"] == 1.0
    assert on["answerable"]["mrr"] == 1.0
    assert on["answerable"]["reranked_queries"] == 2
    assert on["answerable"]["hits_at_4"] == 2
    assert on["unanswerable"]["rejected"] == 1
    assert on["unanswerable"]["max_best_score"] == -9.0
    assert on["unanswerable"]["ground_threshold"] == -6.5

    report = rerank_ablation.build_report(
        base,
        list(store.chunks.values()),
        {
            "rerank_off": {
                "settings": {"rerank_enabled": False},
                **off,
            },
            "rerank_on": {
                "settings": {"rerank_enabled": True},
                **on,
            },
        },
        labelled=LABELLED_SMALL,
        unanswerable=UNANSWERABLE_SMALL,
    )
    assert report["delta"]["mrr"] == 0.25
    assert report["corpus"] == {
        "documents": 1,
        "active_chunks": 2,
        "embed_model": base.embed_model,
        "rerank_model": base.rerank_model,
    }
    assert len(report["ranking_changes"]) == 1
    assert report["ranking_changes"][0]["query"] == "How much does standard shipping cost?"
    assert report["ranking_changes"][0]["rank_off"] == 2
    assert report["ranking_changes"][0]["rank_on"] == 1

    markdown = rerank_ablation.render_markdown(report)
    assert "# E1 — Reranking ablation" in markdown
    assert "RERANK_ENABLED=false" in markdown
    assert "Recall@4" in markdown
    assert "How much does standard shipping cost?" in markdown


def test_ablation_writes_json_markdown_and_docs(tmp_path: Path) -> None:
    base = Settings(env="ci")
    mode = {
        "settings": {"rerank_enabled": False},
        "answerable": {
            "n": 1,
            "hits_at_4": 1,
            "recall_at_4": 1.0,
            "mrr": 1.0,
            "context_precision_at_4": 1.0,
            "context_recall_at_4": 1.0,
            "not_found_count": 0,
            "reranked_queries": 0,
            "min_top_score": 0.8,
            "max_top_score": 0.8,
            "latency_ms_mean": 10.0,
            "latency_ms_p95": 10.0,
            "rerank_ms_mean": 0.0,
            "rerank_ms_p95": 0.0,
            "cases": [
                {
                    "query": "q",
                    "expected": ["kb/a.md"],
                    "returned": ["kb/a.md"],
                    "rank": 1,
                    "precision": 1.0,
                    "best_score": 0.8,
                    "not_found": False,
                    "reranked": False,
                    "rerank_ms": None,
                    "latency_ms": 10.0,
                }
            ],
        },
        "unanswerable": {
            "n": 1,
            "rejected": 1,
            "rejection_rate": 1.0,
            "max_best_score": 0.2,
            "ground_threshold": 0.5,
            "cases": [],
        },
    }
    on = json.loads(json.dumps(mode))
    on["settings"]["rerank_enabled"] = True
    on["answerable"]["reranked_queries"] = 1
    on["answerable"]["latency_ms_mean"] = 25.0
    on["answerable"]["latency_ms_p95"] = 25.0
    on["answerable"]["rerank_ms_mean"] = 15.0
    on["answerable"]["rerank_ms_p95"] = 15.0
    report = rerank_ablation.build_report(
        base,
        [_chunk_like()],
        {"rerank_off": mode, "rerank_on": on},
        labelled=[("q", {"kb/a.md"})],
        unanswerable=["?"],
    )
    report_dir = tmp_path / "reports"
    docs_path = tmp_path / "docs" / "rerank-ablation.md"

    json_path, md_path = rerank_ablation.write_reports(
        report, report_dir=report_dir, docs_path=docs_path
    )

    assert json_path == report_dir / "E1_rerank.json"
    assert md_path == report_dir / "E1_rerank.md"
    assert json.loads(json_path.read_text(encoding="utf-8"))["experiment"] == "E1_rerank"
    assert md_path.read_text(encoding="utf-8") == docs_path.read_text(encoding="utf-8")
    assert "| MRR | 1.000 | 1.000 | +0.000 |" in md_path.read_text(encoding="utf-8")


async def test_default_ablation_dataset_sizes() -> None:
    assert len(LABELLED) == 26
    assert len(UNANSWERABLE) == 11
    assert all(expected for _, expected in LABELLED)


def _chunk_like() -> Any:
    return stored(uuid.UUID(int=42), source_path="kb/a.md")
