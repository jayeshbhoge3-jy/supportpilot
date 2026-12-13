"""Domain errors. Adapters translate these to HTTP or typed tool results."""

from __future__ import annotations


class DomainError(Exception):
    """Base class for business rule violations."""


class NotFound(DomainError):
    """Resource does not exist or is not owned by the caller.

    The two cases are deliberately indistinguishable to prevent ID enumeration
    (PRD 7.5, FR-01).
    """


class InvalidState(DomainError):
    """Operation is not valid in the current state (for example, expired confirmation)."""


class LimitExceeded(DomainError):
    """A hard, code-enforced limit was hit."""
