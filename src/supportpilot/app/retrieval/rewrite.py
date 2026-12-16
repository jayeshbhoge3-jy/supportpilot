"""Query rewriting for follow-up policy questions (PRD 5.4, Phase 5).

The rewrite is optional and skipped when the question has no pronouns or ellipsis.
Phase 5 uses a deterministic concatenation of the last user turn so tests stay offline
and reproducible; a small-model rewrite can replace this function behind the same
interface without touching the retrieval service.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

_PRONOUN_WORDS = frozenset(
    {
        "it",
        "its",
        "they",
        "them",
        "their",
        "those",
        "these",
        "that",
        "this",
        "he",
        "she",
        "him",
        "her",
    }
)
_ELLIPSIS_PREFIXES = (
    "what about",
    "how about",
    "what if",
    "and ",
    "also ",
    "for ",
    "with ",
    "in that case",
    "same for",
)
_WORD = re.compile(r"[a-z]+")


def needs_rewrite(question: str) -> bool:
    lowered = question.strip().lower()
    if not lowered:
        return False
    if any(lowered.startswith(prefix) for prefix in _ELLIPSIS_PREFIXES):
        return True
    words = set(_WORD.findall(lowered))
    return bool(words & _PRONOUN_WORDS)


def rewrite_query(
    question: str,
    history: Sequence[str],
    *,
    max_context_turns: int = 2,
) -> tuple[str, bool]:
    """Return `(query, rewritten)`; skip when no pronouns/ellipsis or no history."""
    clean = question.strip()
    if not clean or not needs_rewrite(clean):
        return clean, False
    previous = [item.strip() for item in history if item and item.strip()]
    if not previous:
        return clean, False
    context = previous[-max_context_turns:]
    joined = " ".join(item.rstrip(" ?") + "?" for item in context)
    return f"{joined} {clean}", True


__all__ = ["needs_rewrite", "rewrite_query"]
