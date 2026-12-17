"""Escalation queue value objects and status-machine guards (PRD 6.5, FR-36).

The queue is a strict state machine: ``open -> claimed -> resolved``. Claim is
exclusive (a second claim is a conflict), and only the assigned admin may reply
or resolve. The guards are pure functions so the adapter can enforce them under a
row lock and unit tests can exercise every transition without a database.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime

from supportpilot.domain.chat import EscalationView

ESCALATION_STATUSES = ("open", "claimed", "resolved")


class EscalationNotFoundError(Exception):
    """The escalation id does not exist."""


class EscalationConflictError(Exception):
    """The requested transition is invalid for the current status (maps to 409)."""


class EscalationForbiddenError(Exception):
    """The admin is not allowed to act on this escalation (maps to 403)."""


@dataclass(frozen=True)
class AdminCredentials:
    id: uuid.UUID
    email: str
    display_name: str
    role: str
    password_hash: str


@dataclass(frozen=True)
class AdminIdentity:
    id: uuid.UUID
    email: str
    display_name: str
    role: str


def ensure_claimable(escalation: EscalationView) -> None:
    if escalation.status != "open":
        raise EscalationConflictError("Escalation has already been claimed.")


def ensure_assigned(escalation: EscalationView, admin_id: uuid.UUID) -> None:
    """Reply/resolve preconditions: claimed, unresolved and owned by this admin."""
    if escalation.status == "resolved":
        raise EscalationConflictError("Escalation has already been resolved.")
    if escalation.status != "claimed" or escalation.assigned_admin is None:
        raise EscalationConflictError("Claim the escalation before acting on it.")
    if escalation.assigned_admin != admin_id:
        raise EscalationForbiddenError("This escalation is assigned to another admin.")


def next_claim(escalation: EscalationView, admin_id: uuid.UUID, now: datetime) -> dict[str, object]:
    ensure_claimable(escalation)
    return {"status": "claimed", "assigned_admin": admin_id, "claimed_at": now}


def next_resolve(
    escalation: EscalationView, admin_id: uuid.UUID, note: str, now: datetime
) -> dict[str, object]:
    ensure_assigned(escalation, admin_id)
    return {
        "status": "resolved",
        "resolved_at": now,
        "resolution_note": note,
    }
