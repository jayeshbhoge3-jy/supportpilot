"""E1 reranking ablation: RERANK_ENABLED false versus true (PRD Phase 6, 6.7, FR-15).

Everything else is held fixed: the same corpus, embedder, Chroma collection, BM25
index, fusion settings and labelled question sets. The two runs differ only in
``Settings.rerank_enabled``; the same ``FastEmbedReranker`` instance is passed to
the retrieval service in both runs so rerank-off proves the config flag alone
disables the cross-encoder.

Phase 6 reports offline retrieval metrics (recall@4, MRR, an offline context
precision proxy, answerable false not-found rate, unanswerable rejection rate and
latency). RAGAS faithfulness and LLM-judged context precision/recall run in Phase 9
on the full golden set.

Usage::

    uv run python -m evals.rerank_ablation

Writes ``evals/reports/E1_rerank.json`` and ``.md`` plus
``docs/evals/rerank-ablation.md``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.datasets import LABELLED, UNANSWERABLE
from supportpilot.adapters.db.session import create_engine, create_session_factory
from supportpilot.adapters.retrieval import (
    ChromaVectorIndex,
    DbKbStore,
    FastEmbedEmbedder,
    FastEmbedReranker,
    InMemoryKeywordIndex,
)
from supportpilot.app.retrieval import HybridRetrievalService
from supportpilot.app.retrieval.ingest import keyword_documents
from supportpilot.config import Settings, get_settings
from supportpilot.domain.retrieval import RetrievalOutcome

DEFAULT_REPORT_DIR = Path(__file__).resolve().parent / "reports"
DEFAULT_DOCS_PATH = Path(__file__).resolve().parents[1] / "docs" / "evals" / "rerank-ablation.md"
WARM_UP_QUERY = "What is the return window and how much is shipping?"

SCOPE_NOTE = (
    "Offline retrieval metrics only. Faithfulness and LLM-judged context "
    "precision/recall use RAGAS in Phase 9 on the full golden set; Phase 6 "
    "records the E1 retrieval and latency effect on the small labelled set."
)


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile; returns 0.0 for an empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(p / 100.0 * len(ordered)) - 1)
    return ordered[index]


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _round(value: float, digits: int = 4) -> float:
    return round(value, digits)


def _rank_of_expected(outcome: RetrievalOutcome, expected: set[str]) -> int | None:
    for index, hit in enumerate(outcome.hits, start=1):
        if hit.source_path in expected:
            return index
    return None


async def evaluate_mode(
    service: HybridRetrievalService,
    *,
    labelled: Sequence[tuple[str, set[str]]] = LABELLED,
    unanswerable: Sequence[str] = UNANSWERABLE,
) -> dict[str, Any]:
    """Run both labelled sets through one configured retrieval service."""
    answerable_cases: list[dict[str, Any]] = []
    ranks: list[int | None] = []
    precisions: list[float] = []
    latencies: list[float] = []
    rerank_latencies: list[float] = []
    top_scores: list[float] = []
    reranked_flags: list[bool] = []
    not_found_count = 0

    for query, expected in labelled:
        started = time.perf_counter()
        outcome = await service.search(query)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        rank = _rank_of_expected(outcome, expected)
        returned = [hit.source_path for hit in outcome.hits]
        acceptable = sum(1 for source in returned if source in expected)
        precision = acceptable / len(returned) if returned else 0.0

        ranks.append(rank)
        precisions.append(precision)
        latencies.append(elapsed_ms)
        top_scores.append(outcome.best_score)
        reranked_flags.append(outcome.reranked)
        if outcome.rerank_ms is not None:
            rerank_latencies.append(float(outcome.rerank_ms))
        if outcome.not_found:
            not_found_count += 1
        answerable_cases.append(
            {
                "query": query,
                "expected": sorted(expected),
                "returned": returned,
                "rank": rank,
                "precision": _round(precision),
                "best_score": _round(outcome.best_score),
                "not_found": outcome.not_found,
                "reranked": outcome.reranked,
                "rerank_ms": outcome.rerank_ms,
                "latency_ms": _round(elapsed_ms, 2),
            }
        )

    hits = sum(1 for rank in ranks if rank is not None)
    recall = hits / len(labelled) if labelled else 0.0
    mrr = sum(1.0 / rank for rank in ranks if rank is not None) / len(labelled) if labelled else 0.0
    context_precision = _mean(precisions)
    reranked_count = sum(1 for flag in reranked_flags if flag)

    unanswerable_cases: list[dict[str, Any]] = []
    rejected = 0
    best_scores: list[float] = []
    for query in unanswerable:
        started = time.perf_counter()
        outcome = await service.search(query)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if outcome.not_found:
            rejected += 1
        best_scores.append(outcome.best_score)
        unanswerable_cases.append(
            {
                "query": query,
                "rejected": outcome.not_found,
                "best_score": _round(outcome.best_score),
                "reranked": outcome.reranked,
                "latency_ms": _round(elapsed_ms, 2),
                "threshold": outcome.ground_threshold,
            }
        )

    return {
        "answerable": {
            "n": len(labelled),
            "hits_at_4": hits,
            "recall_at_4": _round(recall),
            "mrr": _round(mrr),
            "context_precision_at_4": _round(context_precision),
            "context_recall_at_4": _round(recall),
            "not_found_count": not_found_count,
            "reranked_queries": reranked_count,
            "min_top_score": _round(min(top_scores)) if top_scores else 0.0,
            "max_top_score": _round(max(top_scores)) if top_scores else 0.0,
            "latency_ms_mean": _round(_mean(latencies), 2),
            "latency_ms_p95": _round(percentile(latencies, 95), 2),
            "rerank_ms_mean": _round(_mean(rerank_latencies), 2),
            "rerank_ms_p95": _round(percentile(rerank_latencies, 95), 2),
            "cases": answerable_cases,
        },
        "unanswerable": {
            "n": len(unanswerable),
            "rejected": rejected,
            "rejection_rate": _round(rejected / len(unanswerable)) if unanswerable else 0.0,
            "max_best_score": _round(max(best_scores)) if best_scores else 0.0,
            "ground_threshold": (
                unanswerable_cases[0]["threshold"] if unanswerable_cases else None
            ),
            "cases": unanswerable_cases,
        },
    }


def _delta(off: dict[str, Any], on: dict[str, Any]) -> dict[str, Any]:
    off_answerable = off["answerable"]
    on_answerable = on["answerable"]
    off_unanswerable = off["unanswerable"]
    on_unanswerable = on["unanswerable"]
    return {
        "recall_at_4": _round(on_answerable["recall_at_4"] - off_answerable["recall_at_4"]),
        "mrr": _round(on_answerable["mrr"] - off_answerable["mrr"]),
        "context_precision_at_4": _round(
            on_answerable["context_precision_at_4"] - off_answerable["context_precision_at_4"]
        ),
        "not_found_count": on_answerable["not_found_count"] - off_answerable["not_found_count"],
        "rejection_rate": _round(
            on_unanswerable["rejection_rate"] - off_unanswerable["rejection_rate"]
        ),
        "latency_ms_mean": _round(
            on_answerable["latency_ms_mean"] - off_answerable["latency_ms_mean"], 2
        ),
        "latency_ms_p95": _round(
            on_answerable["latency_ms_p95"] - off_answerable["latency_ms_p95"], 2
        ),
        "rerank_ms_mean": _round(
            on_answerable["rerank_ms_mean"] - off_answerable["rerank_ms_mean"], 2
        ),
    }


def _ranking_changes(
    off_cases: Sequence[dict[str, Any]], on_cases: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    for off_case, on_case in zip(off_cases, on_cases, strict=True):
        if off_case["rank"] != on_case["rank"]:
            changes.append(
                {
                    "query": off_case["query"],
                    "rank_off": off_case["rank"],
                    "rank_on": on_case["rank"],
                    "returned_off": off_case["returned"],
                    "returned_on": on_case["returned"],
                }
            )
    return changes


def build_report(
    base: Settings,
    chunks: Sequence[Any],
    modes: dict[str, Any],
    *,
    labelled: Sequence[tuple[str, set[str]]] = LABELLED,
    unanswerable: Sequence[str] = UNANSWERABLE,
) -> dict[str, Any]:
    return {
        "experiment": "E1_rerank",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "scope": SCOPE_NOTE,
        "corpus": {
            "documents": len({chunk.document_id for chunk in chunks}),
            "active_chunks": len(chunks),
            "embed_model": base.embed_model,
            "rerank_model": base.rerank_model,
        },
        "dataset": {"answerable": len(labelled), "unanswerable": len(unanswerable)},
        "modes": modes,
        "delta": _delta(modes["rerank_off"], modes["rerank_on"]),
        "ranking_changes": _ranking_changes(
            modes["rerank_off"]["answerable"]["cases"],
            modes["rerank_on"]["answerable"]["cases"],
        ),
    }


async def run_ablation(
    base_settings: Settings | None = None,
    *,
    labelled: Sequence[tuple[str, set[str]]] = LABELLED,
    unanswerable: Sequence[str] = UNANSWERABLE,
) -> dict[str, Any]:
    """Run E1 against the configured stores; only ``rerank_enabled`` changes."""
    base = base_settings or get_settings()
    engine = create_engine(base)
    try:
        session_factory = create_session_factory(engine)
        store = DbKbStore(session_factory)
        chunks = await store.list_active_chunks()
        if not chunks:
            raise RuntimeError("KB is empty: run `make seed` and `make ingest` first")
        embedder = await asyncio.to_thread(FastEmbedEmbedder, base.embed_model)
        vector = ChromaVectorIndex(base.chroma_url)
        keyword = InMemoryKeywordIndex()
        await keyword.rebuild(keyword_documents(chunks))
        reranker = FastEmbedReranker(base.rerank_model)

        modes: dict[str, Any] = {}
        for name, enabled in (("rerank_off", False), ("rerank_on", True)):
            settings = base.model_copy(update={"rerank_enabled": enabled})
            service = HybridRetrievalService(
                settings,
                embedder,
                vector,
                keyword,
                store,
                reranker=reranker,
            )
            # Warm the embedder and (for rerank_on) the cross-encoder so steady-state
            # latency is measured; the warm-up result is discarded.
            await service.search(WARM_UP_QUERY)
            evaluated = await evaluate_mode(service, labelled=labelled, unanswerable=unanswerable)
            modes[name] = {
                "settings": {
                    "rerank_enabled": enabled,
                    "rerank_n": settings.rerank_n,
                    "final_k": settings.final_k,
                    "t_ground": settings.t_ground,
                    "t_ground_rerank": settings.t_ground_rerank,
                },
                **evaluated,
            }
    finally:
        await engine.dispose()

    return build_report(
        base,
        chunks,
        modes,
        labelled=labelled,
        unanswerable=unanswerable,
    )


def _rank_label(rank: int | None) -> str:
    return str(rank) if rank is not None else "miss"


def render_markdown(report: dict[str, Any]) -> str:
    off = report["modes"]["rerank_off"]
    on = report["modes"]["rerank_on"]
    delta = report["delta"]
    off_a, on_a = off["answerable"], on["answerable"]
    off_u, on_u = off["unanswerable"], on["unanswerable"]
    corpus = report["corpus"]

    def signed(value: float, digits: int = 3) -> str:
        return f"{value:+.{digits}f}"

    off_settings = off["settings"]
    on_settings = on["settings"]
    t_ground = off_settings.get("t_ground", off_u.get("ground_threshold", 0.5))
    rerank_n = on_settings.get("rerank_n", "configured")
    t_ground_rerank = on_settings.get("t_ground_rerank", on_u.get("ground_threshold", "configured"))

    lines = [
        "# E1 — Reranking ablation (Phase 6)",
        "",
        f"Generated: {report['generated_at']}  ",
        f"Corpus: {corpus['documents']} documents, {corpus['active_chunks']} active chunks  ",
        (
            f"Models: `{corpus['embed_model']}` embeddings, "
            f"`{corpus['rerank_model']}` cross-encoder  "
        ),
        (
            f"Dataset: {report['dataset']['answerable']} labelled answerable questions, "
            f"{report['dataset']['unanswerable']} unanswerable questions"
        ),
        "",
        "## Toggle under test",
        "",
        "Only `Settings.rerank_enabled` changes between runs; the embedder, Chroma",
        "collection, BM25 index, RRF settings and the reranker instance are shared.",
        "",
        f"- `rerank_off`: `RERANK_ENABLED=false`, baseline grounding score with "
        f"`T_ground={t_ground}`.",
        f"- `rerank_on`: `RERANK_ENABLED=true`, cross-encoder rescoring of up to "
        f"`rerank_n={rerank_n}` candidates with "
        f"`T_ground_rerank={t_ground_rerank}`.",
        "",
        "## Results",
        "",
        "| Metric | Rerank off | Rerank on | Delta (on - off) |",
        "| --- | ---: | ---: | ---: |",
        (
            f"| Recall@4 ({off_a['hits_at_4']}/{off_a['n']} → {on_a['hits_at_4']}/{on_a['n']}) "
            f"| {off_a['recall_at_4']:.3f} | {on_a['recall_at_4']:.3f} "
            f"| {signed(delta['recall_at_4'])} |"
        ),
        (f"| MRR | {off_a['mrr']:.3f} | {on_a['mrr']:.3f} | {signed(delta['mrr'])} |"),
        (
            f"| Context precision@4 (offline proxy) "
            f"| {off_a['context_precision_at_4']:.3f} | {on_a['context_precision_at_4']:.3f} "
            f"| {signed(delta['context_precision_at_4'])} |"
        ),
        (
            f"| Answerable false not-found | {off_a['not_found_count']} "
            f"| {on_a['not_found_count']} | {delta['not_found_count']:+d} |"
        ),
        (
            f"| Unanswerable rejection rate ({off_u['rejected']}/{off_u['n']} → "
            f"{on_u['rejected']}/{on_u['n']}) | {off_u['rejection_rate']:.3f} "
            f"| {on_u['rejection_rate']:.3f} | {signed(delta['rejection_rate'])} |"
        ),
        (
            f"| Search latency mean (ms) | {off_a['latency_ms_mean']:.1f} "
            f"| {on_a['latency_ms_mean']:.1f} | {delta['latency_ms_mean']:+.1f} |"
        ),
        (
            f"| Search latency p95 (ms) | {off_a['latency_ms_p95']:.1f} "
            f"| {on_a['latency_ms_p95']:.1f} | {delta['latency_ms_p95']:+.1f} |"
        ),
        (
            f"| Rerank stage mean (ms) | n/a | {on_a['rerank_ms_mean']:.1f} "
            f"| {delta['rerank_ms_mean']:+.1f} |"
        ),
        "",
        f"Reranked queries in `rerank_on`: {on_a['reranked_queries']}/{on_a['n']} "
        f"(off: {off_a['reranked_queries']}/{off_a['n']}).  ",
        (
            f"Grounding margin: answerable min top score {off_a['min_top_score']:.3f} "
            f"(off) / {on_a['min_top_score']:.3f} (on); unanswerable max best score "
            f"{off_u['max_best_score']:.3f} (off) / {on_u['max_best_score']:.3f} (on)."
        ),
        "",
        "## Rank changes on the labelled set",
        "",
    ]
    changes = report.get("ranking_changes") or []
    if changes:
        lines.extend(
            [
                "| Query | Rank off | Rank on | Top-4 off | Top-4 on |",
                "| --- | ---: | ---: | --- | --- |",
            ]
        )
        for change in changes:
            lines.append(
                f"| {change['query']} | {_rank_label(change['rank_off'])} "
                f"| {_rank_label(change['rank_on'])} "
                f"| {', '.join(change['returned_off'])} "
                f"| {', '.join(change['returned_on'])} |"
            )
    else:
        lines.append(
            "No top-4 rank changes; both modes placed an acceptable document at the "
            "same rank for every labelled question."
        )

    lines.extend(
        [
            "",
            "## Notes on method",
            "",
            f"- {report['scope']}",
            "- `context_precision_at_4` is the offline proxy `acceptable returned / returned`; "
            "`context_recall_at_4` equals Recall@4 on this set.",
            "- Latency is end-to-end `HybridRetrievalService.search` wall time per question "
            "(dense + BM25 + fusion + optional rerank), after one warm-up query per mode.",
            "- Both modes share one `FastEmbedReranker` instance; with `RERANK_ENABLED=false` "
            "the retrieval service never calls it.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "make eval-ablation",
            "# or: uv run python -m evals.rerank_ablation",
            "```",
            "",
            "Prerequisites: `docker compose up -d`, `make migrate`, `make seed`, `make ingest`.",
            "",
        ]
    )
    return "\n".join(lines)


def write_reports(
    report: dict[str, Any],
    *,
    report_dir: Path = DEFAULT_REPORT_DIR,
    docs_path: Path = DEFAULT_DOCS_PATH,
    markdown: str | None = None,
) -> tuple[Path, Path]:
    rendered = markdown if markdown is not None else render_markdown(report)
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "E1_rerank.json"
    md_path = report_dir / "E1_rerank.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(rendered, encoding="utf-8")
    docs_path.parent.mkdir(parents=True, exist_ok=True)
    docs_path.write_text(rendered, encoding="utf-8")
    return json_path, md_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the E1 reranking ablation")
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--docs-path", type=Path, default=DEFAULT_DOCS_PATH)
    parser.add_argument(
        "--no-write", action="store_true", help="run and print without writing reports"
    )
    args = parser.parse_args(argv)
    # Windows consoles default to cp1252; report text uses arrows and em dashes.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    report = asyncio.run(run_ablation())
    markdown = render_markdown(report)
    if not args.no_write:
        json_path, md_path = write_reports(
            report,
            report_dir=args.report_dir,
            docs_path=args.docs_path,
            markdown=markdown,
        )
        print(f"Wrote {json_path} and {md_path} (plus {args.docs_path})")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
