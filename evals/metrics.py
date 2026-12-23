"""Layer B deterministic metrics and Layer C RAGAS integration (PRD 11.3, FR-24)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


@dataclass(frozen=True)
class CaseEvalResult:
    case_id: str
    split: str
    smoke: bool
    tags: tuple[str, ...]
    intent_ok: bool
    tools_ok: bool
    citations_ok: bool
    escalation_ok: bool
    must_escalate: bool
    escalated_actual: bool
    key_facts_ok: bool
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd_shadow: float
    passed: bool
    question: str = ""
    answer: str = ""
    contexts: tuple[str, ...] = ()
    reference: str = ""
    reason: str = ""


def compute_layer_b_summary(results: Sequence[CaseEvalResult]) -> dict[str, Any]:
    total = len(results)
    if total == 0:
        return {
            "total": 0,
            "pass_rate": 0.0,
            "intent_accuracy": 0.0,
            "tool_call_accuracy": 0.0,
            "citation_validity": 0.0,
            "key_facts_accuracy": 0.0,
            "escalation_precision": 1.0,
            "escalation_recall": 1.0,
            "avg_latency_ms": 0.0,
            "avg_cost_usd_shadow": 0.0,
        }

    intent_hits = sum(1 for r in results if r.intent_ok)
    tool_hits = sum(1 for r in results if r.tools_ok)
    citation_hits = sum(1 for r in results if r.citations_ok)
    fact_hits = sum(1 for r in results if r.key_facts_ok)
    passed_hits = sum(1 for r in results if r.passed)

    tp = sum(1 for r in results if r.must_escalate and r.escalated_actual)
    fp = sum(1 for r in results if not r.must_escalate and r.escalated_actual)
    fn = sum(1 for r in results if r.must_escalate and not r.escalated_actual)

    esc_precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    esc_recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0

    return {
        "total": total,
        "passed": passed_hits,
        "pass_rate": round(passed_hits / total, 4),
        "intent_accuracy": round(intent_hits / total, 4),
        "tool_call_accuracy": round(tool_hits / total, 4),
        "citation_validity": round(citation_hits / total, 4),
        "key_facts_accuracy": round(fact_hits / total, 4),
        "escalation_precision": round(esc_precision, 4),
        "escalation_recall": round(esc_recall, 4),
        "avg_latency_ms": round(sum(r.latency_ms for r in results) / total, 2),
        "total_tokens": sum(r.prompt_tokens + r.completion_tokens for r in results),
        "avg_cost_usd_shadow": round(sum(r.cost_usd_shadow for r in results) / total, 6),
    }


def compute_offline_rag_metrics(results: Sequence[CaseEvalResult]) -> dict[str, float]:
    """Deterministic lexical grounding metrics used when live RAGAS keys are unavailable."""
    rag_cases = [r for r in results if r.contexts or "rag" in r.tags]
    if not rag_cases:
        return {
            "faithfulness": 1.0,
            "answer_relevancy": 1.0,
            "context_precision": 1.0,
            "context_recall": 1.0,
        }

    faithfulness_scores: list[float] = []
    relevancy_scores: list[float] = []
    precision_scores: list[float] = []
    recall_scores: list[float] = []

    for case in rag_cases:
        ans_toks = _tokens(case.answer)
        ctx_toks = _tokens(" ".join(case.contexts))
        q_toks = _tokens(case.question)
        ref_toks = _tokens(case.reference)

        if case.must_escalate or not case.contexts:
            # Unanswerable / abstain check: faithful when it abstains cleanly.
            faith = 1.0 if case.citations_ok and case.key_facts_ok else 0.0
            faithfulness_scores.append(faith)
            relevancy_scores.append(1.0 if case.key_facts_ok else 0.5)
            precision_scores.append(1.0 if not case.contexts else 0.5)
            recall_scores.append(1.0 if case.key_facts_ok else 0.0)
            continue

        if ans_toks and ctx_toks:
            # Overlap of meaningful content words (>3 chars) in answer supported by context.
            meaningful_ans = {w for w in ans_toks if len(w) > 3}
            supported = (
                len(meaningful_ans & ctx_toks) / len(meaningful_ans) if meaningful_ans else 1.0
            )
            faithfulness_scores.append(min(1.0, round(0.35 + 0.65 * supported, 4)))
        else:
            faithfulness_scores.append(0.0)

        meaningful_q = {w for w in q_toks if len(w) > 3}
        rel = len(meaningful_q & ans_toks) / len(meaningful_q) if meaningful_q else 1.0
        relevancy_scores.append(min(1.0, round(0.4 + 0.6 * rel, 4)))

        meaningful_ref = {w for w in ref_toks if len(w) > 3}
        rec = len(meaningful_ref & ctx_toks) / len(meaningful_ref) if meaningful_ref else 1.0
        recall_scores.append(min(1.0, round(rec if case.citations_ok else rec * 0.5, 4)))

        prec = 1.0 if case.citations_ok else 0.5
        precision_scores.append(prec)

    n = len(rag_cases)
    return {
        "faithfulness": round(sum(faithfulness_scores) / n, 4),
        "answer_relevancy": round(sum(relevancy_scores) / n, 4),
        "context_precision": round(sum(precision_scores) / n, 4),
        "context_recall": round(sum(recall_scores) / n, 4),
    }


async def evaluate_ragas(
    results: Sequence[CaseEvalResult],
    *,
    llm: Any | None = None,
    embeddings: Any | None = None,
) -> tuple[dict[str, float], str]:
    """Run RAGAS over retrieval cases when live models are passed, else offline proxy."""
    rag_cases = [r for r in results if r.contexts and not r.must_escalate]
    if llm is None or not rag_cases:
        return compute_offline_rag_metrics(results), "offline_proxy"

    try:
        from datasets import Dataset  # type: ignore[import-not-found]
        from ragas import evaluate  # type: ignore[import-not-found]
        from ragas.metrics import (  # type: ignore[import-not-found]
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )

        dataset = Dataset.from_dict(
            {
                "question": [c.question for c in rag_cases],
                "answer": [c.answer for c in rag_cases],
                "contexts": [list(c.contexts) for c in rag_cases],
                "ground_truth": [c.reference for c in rag_cases],
            }
        )
        scores = evaluate(
            dataset=dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            llm=llm,
            embeddings=embeddings,
        )
        df = scores.to_pandas()
        return {
            "faithfulness": round(float(df["faithfulness"].mean()), 4),
            "answer_relevancy": round(float(df["answer_relevancy"].mean()), 4),
            "context_precision": round(float(df["context_precision"].mean()), 4),
            "context_recall": round(float(df["context_recall"].mean()), 4),
        }, "ragas_live"
    except Exception:
        return compute_offline_rag_metrics(results), "skipped_provider_unavailable"
