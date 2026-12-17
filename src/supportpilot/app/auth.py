"""Customer JWT issuance and verification (PRD 7.5).

Tokens live in browser memory; the API is stateless. Claims carry only the customer
UUID and the role. Refresh tokens are intentionally omitted until a later phase adds
an inventory endpoint; demo sessions can simply log in again.
"""

from __future__ import annotations

import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, cast

import jwt
from jwt import InvalidTokenError

from supportpilot.config import Settings

ISSUER = "supportpilot"
AUDIENCE = "supportpilot-customer"
ADMIN_AUDIENCE = "supportpilot-admin"
ALGORITHM = "HS256"
ADMIN_ROLES = ("admin", "read_only")


class AuthError(Exception):
    """A bearer token is missing, malformed, expired or has the wrong role."""


@dataclass(frozen=True)
class Principal:
    customer_id: uuid.UUID
    role: Literal["customer"]
    expires_at: datetime


@dataclass(frozen=True)
class AdminPrincipal:
    admin_id: uuid.UUID
    role: Literal["admin", "read_only"]
    expires_at: datetime


def issue_customer_token(
    settings: Settings,
    customer_id: uuid.UUID,
    *,
    now: datetime | None = None,
) -> tuple[str, datetime]:
    issued_at = now or datetime.now(UTC)
    expires_at = issued_at + timedelta(minutes=settings.jwt_ttl_minutes)
    payload: dict[str, Any] = {
        "sub": str(customer_id),
        "role": "customer",
        "iss": ISSUER,
        "aud": AUDIENCE,
        "iat": int(issued_at.timestamp()),
        "exp": int(expires_at.timestamp()),
        "jti": secrets.token_hex(8),
    }
    token = jwt.encode(
        payload,
        settings.jwt_secret.get_secret_value(),
        algorithm=ALGORITHM,
    )
    return token, expires_at


def decode_customer_token(
    settings: Settings,
    token: str,
    *,
    now: datetime | None = None,
) -> Principal:
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[ALGORITHM],
            audience=AUDIENCE,
            issuer=ISSUER,
            options={"require": ["exp", "iat", "sub", "aud", "iss"]},
        )
        if payload.get("role") != "customer":
            raise AuthError("wrong role")
        customer_id = uuid.UUID(str(payload["sub"]))
        expires_at = datetime.fromtimestamp(int(payload["exp"]), tz=UTC)
    except (InvalidTokenError, KeyError, TypeError, ValueError) as exc:
        raise AuthError("invalid or expired token") from exc
    moment = now or datetime.now(UTC)
    if expires_at <= moment:
        raise AuthError("invalid or expired token")
    return Principal(customer_id=customer_id, role="customer", expires_at=expires_at)


def issue_admin_token(
    settings: Settings,
    admin_id: uuid.UUID,
    *,
    role: Literal["admin", "read_only"] = "admin",
    now: datetime | None = None,
) -> tuple[str, datetime]:
    """Signed with the separate admin session secret and audience (PRD 7.5)."""
    issued_at = now or datetime.now(UTC)
    expires_at = issued_at + timedelta(minutes=settings.admin_session_ttl_minutes)
    payload: dict[str, Any] = {
        "sub": str(admin_id),
        "role": role,
        "iss": ISSUER,
        "aud": ADMIN_AUDIENCE,
        "iat": int(issued_at.timestamp()),
        "exp": int(expires_at.timestamp()),
        "jti": secrets.token_hex(8),
    }
    token = jwt.encode(
        payload,
        settings.admin_session_secret.get_secret_value(),
        algorithm=ALGORITHM,
    )
    return token, expires_at


def decode_admin_token(
    settings: Settings,
    token: str,
    *,
    now: datetime | None = None,
) -> AdminPrincipal:
    try:
        payload = jwt.decode(
            token,
            settings.admin_session_secret.get_secret_value(),
            algorithms=[ALGORITHM],
            audience=ADMIN_AUDIENCE,
            issuer=ISSUER,
            options={"require": ["exp", "iat", "sub", "aud", "iss"]},
        )
        role = payload.get("role")
        if role not in ADMIN_ROLES:
            raise AuthError("wrong role")
        admin_id = uuid.UUID(str(payload["sub"]))
        expires_at = datetime.fromtimestamp(int(payload["exp"]), tz=UTC)
    except (InvalidTokenError, KeyError, TypeError, ValueError) as exc:
        raise AuthError("invalid or expired token") from exc
    moment = now or datetime.now(UTC)
    if expires_at <= moment:
        raise AuthError("invalid or expired token")
    return AdminPrincipal(
        admin_id=admin_id,
        role=cast(Literal["admin", "read_only"], role),
        expires_at=expires_at,
    )
