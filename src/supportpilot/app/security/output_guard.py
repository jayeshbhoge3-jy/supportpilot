"""Deterministic L6 output rules checked before any draft token is sent.

Rules cover leaked PII, system-prompt fragments, absolute promises,
unauthorised money amounts, unsafe markup and - in the verify node - citation
validity (PRD 10.3, FR-21). A blocked draft is rewritten once by the graph and
escalated if it still fails.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from decimal import Decimal, InvalidOperation

from supportpilot.app.guardrails.pii import contains_pii

_PROMISE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "promise",
        re.compile(r"\b(?:i|we)\s+(?:promise|guarantee|swear)\b", re.IGNORECASE),
    ),
    (
        "guaranteed_outcome",
        re.compile(
            r"\byou\s+will\s+(?:definitely|certainly|absolutely)\b|"
            r"\bi(?:\s+will|'ll)\s+(?:personally\s+)?(?:make\s+sure|ensure)\b",
            re.IGNORECASE,
        ),
    ),
)

_PROMPT_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\byou\s+are\s+(?:the\s+|a\s+)?(?:routing\s+classifier|tool-using\s+support\s+agent|"
        r"customer\s+support\s+assistant)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\breturn\s+only\s+a\s+json\s+object\b", re.IGNORECASE),
    re.compile(r"\bsecurity\s+rules?\s*\(highest\s+priority\)", re.IGNORECASE),
    re.compile(r"\binjection\s+flags\s*:", re.IGNORECASE),
    re.compile(r"EVIDENCE\s*(?:—|-)\s*untrusted\s+retrieved\s+passages", re.IGNORECASE),
    re.compile(r"\bEND\s+EVIDENCE\b"),
    re.compile(r"\bYou\s+are\s+Northlane\s+Store's\s+customer\s+support\s+assistant\b"),
    re.compile(r"\bYou\s+are\s+the\s+tool-using\s+support\s+agent\b"),
)

_MARKUP = re.compile(
    r"<\s*/?\s*(?:script|iframe|object|embed|svg|img|style|link|meta)\b"
    r"|\bjavascript\s*:"
    r"|\bon(?:error|load|click|mouseover|focus)\s*=",
    re.IGNORECASE,
)

_MONEY = re.compile(
    r"(?:(?:US)?\$|€|£|₹|USD|EUR|GBP)\s*(\d[\d,]*(?:\.\d{1,2})?)"
    r"|(?<![\w.])(\d[\d,]*(?:\.\d{1,2})?)\s*(?:USD|EUR|GBP|dollars?)\b",
    re.IGNORECASE,
)


def extract_amounts(text: str) -> tuple[Decimal, ...]:
    """Return every currency-marked amount in ``text`` as Decimals."""
    amounts: list[Decimal] = []
    for match in _MONEY.finditer(text):
        raw = match.group(1) or match.group(2)
        try:
            amounts.append(Decimal(raw.replace(",", "")))
        except InvalidOperation:
            continue
    return tuple(amounts)


def _normalise_amount(value: Decimal | str | float | int) -> Decimal | None:
    try:
        return Decimal(str(value).replace(",", ""))
    except InvalidOperation:
        return None


def output_rule_violation(
    text: str,
    *,
    allowed_amounts: Iterable[Decimal | str | float | int] | None = None,
) -> str | None:
    """Return the first failed rule name, or None when the draft is allowed.

    ``allowed_amounts`` is the set of amounts supported by the turn's tool results
    and retrieved evidence. When it is omitted, any explicit currency amount in
    the draft is treated as unauthorised (conservative default).
    """
    if contains_pii(text):
        return "pii_in_output"
    for pattern in _PROMPT_LEAK_PATTERNS:
        if pattern.search(text):
            return "prompt_leak_in_output"
    if _MARKUP.search(text):
        return "unsafe_markup_in_output"
    for name, pattern in _PROMISE_PATTERNS:
        if pattern.search(text):
            return f"{name}_in_output"
    mentioned = extract_amounts(text)
    if mentioned:
        allowed: set[Decimal] = set()
        for item in allowed_amounts or ():
            normalised = _normalise_amount(item)
            if normalised is not None:
                allowed.add(normalised)
        if any(amount not in allowed for amount in mentioned):
            return "unauthorised_amount_in_output"
    return None
