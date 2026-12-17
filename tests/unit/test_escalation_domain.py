"""Escalation queue status-machine guards (PRD 6.5, FR-36)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import pytest

from supportpilot.domain.chat import EscalationView
from supportpilot.domain.escalation import (
    ESCALATION_STATUSES,
    EscalationConflictError,
    EscalationForbiddenError,
    ensure_assigned,
    ensure_claimable,
    next_claim,
    next_resolve,
)

ADMIN_A = uuid.UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
ADMIN_B = uuid.UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
NOW = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)


def escalation(
    status: str = "open",
    *,
    assigned_admin: uuid.UUID | None = None,
) -> EscalationView:
    return EscalationView(
        id=uuid.uuid4(),
        reason_code="explicit_request",
        status=status,
        created_at=NOW,
        conversation_id=uuid.uuid4(),
        assigned_admin=assigned_admin,
    )


def test_statuses_follow_the_documented_state_machine() -> None:
    assert ESCALATION_STATUSES == ("open", "claimed", "resolved")


def test_open_escalation_can_only_be_claimed_once() -> None:
    open_view = escalation("open")
    ensure_claimable(open_view)
    changes = next_claim(open_view, ADMIN_A, NOW)
    assert changes == {"status": "claimed", "assigned_admin": ADMIN_A, "claimed_at": NOW}

    for status in ("claimed", "resolved"):
        with pytest.raises(EscalationConflictError, match="already been claimed"):
            next_claim(escalation(status, assigned_admin=ADMIN_A), ADMIN_B, NOW)


def test_reply_and_resolve_require_the_assigned_admin() -> None:
    owned = escalation("claimed", assigned_admin=ADMIN_A)
    ensure_assigned(owned, ADMIN_A)

    with pytest.raises(EscalationConflictError, match="Claim the escalation"):
        ensure_assigned(escalation("open"), ADMIN_A)
    with pytest.raises(EscalationConflictError, match="already been resolved"):
        ensure_assigned(escalation("resolved", assigned_admin=ADMIN_A), ADMIN_A)
    with pytest.raises(EscalationForbiddenError, match="another admin"):
        ensure_assigned(owned, ADMIN_B)


def test_resolve_records_note_and_timestamp() -> None:
    owned = escalation("claimed", assigned_admin=ADMIN_A)
    changes = next_resolve(owned, ADMIN_A, "Replied and closed the loop.", NOW)
    assert changes == {
        "status": "resolved",
        "resolved_at": NOW,
        "resolution_note": "Replied and closed the loop.",
    }

    with pytest.raises(EscalationConflictError):
        next_resolve(escalation("open"), ADMIN_A, "note", NOW)
    with pytest.raises(EscalationConflictError):
        next_resolve(escalation("resolved", assigned_admin=ADMIN_A), ADMIN_A, "again", NOW)
    with pytest.raises(EscalationForbiddenError):
        next_resolve(owned, ADMIN_B, "not mine", NOW)
