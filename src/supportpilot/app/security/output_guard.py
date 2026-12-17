"""Deterministic output rules for the confidence gate (PRD 6.5, Phase 7 preview).

Phase 6 checks the rules the confidence score needs: no leaked PII and no
unauthorised promises. Citation validity stays in the verify node because it
depends on the retrieved chunk set. Phase 7 expands this module with prompt-leak
and injection checks.
"""

from __future__ import annotations

import re

from supportpilot.app.security.sanitize import contains_pii

_PROMISE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "promise",
        re.compile(r"\b(?:i|we)\s+(?:promise|guarantee|swear)\b", re.IGNORECASE),
    ),
    (
        "guaranteed_outcome",
        re.compile(
            r"\byou\s+will\s+(?:definitely|certainly|absolutely)\b|"
            r"\bi\s+will\s+(?:personally\s+)?(?:make\s+sure|ensure)\b",
            re.IGNORECASE,
        ),
    ),
)


def output_rule_violation(text: str) -> str | None:
    """Return the first failed rule name, or None when the draft is allowed."""
    if contains_pii(text):
        return "pii_in_output"
    for name, pattern in _PROMISE_PATTERNS:
        if pattern.search(text):
            return f"{name}_in_output"
    return None
