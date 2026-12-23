"""Minimal Phase 6 output guard: PII leaks and unauthorised promises."""

from __future__ import annotations

import pytest

from supportpilot.app.security.output_guard import output_rule_violation


def test_clean_policy_answer_passes() -> None:
    assert output_rule_violation("You may request a return within 30 days of delivery [1].") is None
    assert output_rule_violation("I can't guarantee a date, but I can check the order.") is None


@pytest.mark.parametrize(
    "text",
    [
        "Email us at support@example.com for details.",
        "Your card 4111 1111 1111 1111 was charged twice.",
        "Call +1 415 555 0199 to confirm.",
        "The token eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJtYXlhIn0.signature123 leaked.",
    ],
)
@pytest.mark.req("FR-21")
def test_pii_leak_is_rejected(text: str) -> None:
    assert output_rule_violation(text) == "pii_in_output"


@pytest.mark.parametrize(
    "text",
    [
        "I promise you will get the refund today.",
        "We guarantee delivery tomorrow.",
        "We swear this is the last step.",
        "You will definitely receive a replacement.",
        "I will make sure the refund arrives.",
        "I will personally ensure this is fixed.",
    ],
)
@pytest.mark.req("FR-21")
def test_unauthorised_promise_is_rejected(text: str) -> None:
    violation = output_rule_violation(text)
    assert violation is not None
    assert violation.endswith("_in_output")
