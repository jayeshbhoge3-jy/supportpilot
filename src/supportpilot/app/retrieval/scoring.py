"""Baseline grounding score for the retrieval pipeline without a cross-encoder.

Phase 5 runs the retrieval baseline without reranking (PRD Phase 5). The threshold
`T_ground` still needs a comparable 0..1 relevance score to reject unanswerable
questions. The baseline combines query-term coverage with a normalized dense cosine
similarity. The mapping and threshold are calibrated on the labelled query set (see
`docs/evals/retrieval-report.md`). Phase 6 replaces this score with the cross-encoder
reranker score when `RERANK_ENABLED=true`.

When dense search is unavailable (`dense_score is None`) the score falls back to
query-term coverage alone so BM25-only degraded mode still returns strong matches.
"""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "customer",
        "customers",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "help",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "know",
        "long",
        "many",
        "me",
        "much",
        "my",
        "need",
        "northlane",
        "of",
        "offer",
        "offers",
        "on",
        "or",
        "our",
        "please",
        "policies",
        "policy",
        "provide",
        "question",
        "questions",
        "should",
        "so",
        "store",
        "support",
        "tell",
        "thank",
        "thanks",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "want",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

DENSE_FLOOR = 0.50
DENSE_CEILING = 0.90


def _stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        base = token[:-3]
        if len(base) > 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if len(token) > 4 and token.endswith("ed"):
        base = token[:-2]
        if len(base) > 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def content_terms(text: str) -> list[str]:
    terms: list[str] = []
    for raw in _WORD.findall(text.lower()):
        if raw in STOPWORDS:
            continue
        if raw.isdigit():
            continue
        terms.append(_stem(raw))
    return terms


def lexical_coverage(query: str, text: str) -> float:
    terms = content_terms(query)
    if not terms:
        return 0.0
    text_terms = set(content_terms(text))
    matched = sum(1 for term in terms if term in text_terms)
    return matched / len(terms)


def baseline_score(query: str, text: str, dense_score: float | None) -> float:
    coverage = lexical_coverage(query, text)
    if dense_score is None:
        return round(coverage, 6)
    dense_norm = max(
        0.0,
        min(1.0, (dense_score - DENSE_FLOOR) / (DENSE_CEILING - DENSE_FLOOR)),
    )
    return round(0.25 * coverage + 0.75 * dense_norm, 6)


__all__ = ["baseline_score", "content_terms", "lexical_coverage"]
