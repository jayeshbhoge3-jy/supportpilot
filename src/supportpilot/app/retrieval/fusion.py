"""Reciprocal Rank Fusion (PRD 5.4, listing 5.4).

`score(d) = sum over rank lists of 1 / (k + rank)`, with 1-based ranks. RRF needs no
score normalization, and ties are broken deterministically by stringified ID so the
pipeline is reproducible across runs.
"""

from __future__ import annotations

import uuid
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

RRF_K = 60


@dataclass(frozen=True)
class FusedHit:
    item: Hashable
    score: float


def rrf_fuse(
    ranked_lists: Sequence[Sequence[Hashable]],
    *,
    k: int = RRF_K,
    limit: int | None = None,
) -> list[FusedHit]:
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[Hashable, float] = {}
    for ranked in ranked_lists:
        seen: set[Hashable] = set()
        for rank, item in enumerate(ranked, start=1):
            if item in seen:
                continue
            seen.add(item)
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    ordered = sorted(
        scores.items(),
        key=lambda pair: (-pair[1], _sort_key(pair[0])),
    )
    if limit is not None:
        ordered = ordered[: max(0, limit)]
    return [FusedHit(item=item, score=score) for item, score in ordered]


def _sort_key(item: Hashable) -> str:
    if isinstance(item, uuid.UUID):
        return str(item)
    return str(item)


__all__ = ["RRF_K", "FusedHit", "rrf_fuse"]
