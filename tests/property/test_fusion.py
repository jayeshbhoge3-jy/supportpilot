"""Property tests for Reciprocal Rank Fusion (PRD 5.4)."""

from __future__ import annotations

import itertools

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from supportpilot.app.retrieval.fusion import rrf_fuse

ids = st.integers(min_value=0, max_value=50)


@st.composite
def ranked_lists(draw: st.DrawFn) -> list[list[int]]:
    count = draw(st.integers(min_value=1, max_value=4))
    lists: list[list[int]] = []
    for _ in range(count):
        size = draw(st.integers(min_value=0, max_value=10))
        lists.append(draw(st.lists(ids, min_size=size, max_size=size)))
    return lists


@given(ranked_lists())
@settings(max_examples=150)
def test_fusion_contains_exactly_the_union_of_inputs(lists: list[list[int]]) -> None:
    fused = rrf_fuse(lists)
    expected_union = {item for ranked in lists for item in ranked}
    assert {hit.item for hit in fused} == expected_union
    assert len(fused) == len(expected_union)


@given(ranked_lists())
@settings(max_examples=150)
def test_scores_are_positive_and_order_is_descending_with_stable_ties(
    lists: list[list[int]],
) -> None:
    fused = rrf_fuse(lists)
    assert all(hit.score > 0 for hit in fused)
    for left, right in itertools.pairwise(fused):
        assert left.score >= right.score
        if left.score == right.score:
            assert str(left.item) < str(right.item)
    assert rrf_fuse(lists) == fused


@given(st.lists(st.integers(min_value=0, max_value=20), min_size=1, max_size=8))
@settings(max_examples=100)
def test_duplicates_within_one_ranked_list_are_counted_once(items: list[int]) -> None:
    expected: dict[int, float] = {}
    for rank, item in enumerate(items, start=1):
        if item not in expected:
            expected[item] = 1.0 / (60 + rank)
    fused = rrf_fuse([items])
    assert {hit.item: hit.score for hit in fused} == expected
    assert len(fused) == len(expected)
    assert rrf_fuse([[items[0], items[0]]]) == rrf_fuse([[items[0]]])


@given(st.lists(ids, min_size=1, max_size=8))
@settings(max_examples=100)
def test_single_list_scores_match_formula_and_order_matches_input(items: list[int]) -> None:
    unique: list[int] = []
    for item in items:
        if item not in unique:
            unique.append(item)
    k = 60
    fused = rrf_fuse([unique], k=k)
    assert [hit.item for hit in fused] == unique
    assert [hit.score for hit in fused] == [1.0 / (k + rank) for rank in range(1, len(unique) + 1)]


@given(ranked_lists(), st.integers(min_value=1, max_value=10))
@settings(max_examples=100)
def test_limit_returns_prefix_of_unlimited_result(lists: list[list[int]], limit: int) -> None:
    full = rrf_fuse(lists)
    limited = rrf_fuse(lists, limit=limit)
    assert limited == full[:limit]
    assert rrf_fuse(lists, limit=0) == []


@given(st.lists(ids, unique=True, min_size=1, max_size=10))
def test_larger_k_lowers_scores(items: list[int]) -> None:
    low_k = rrf_fuse([items], k=10)
    high_k = rrf_fuse([items], k=100)
    assert [hit.item for hit in low_k] == [hit.item for hit in high_k]
    assert all(low.score > high.score for low, high in zip(low_k, high_k, strict=True))


def test_invalid_k_is_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        rrf_fuse([[1, 2]], k=0)
