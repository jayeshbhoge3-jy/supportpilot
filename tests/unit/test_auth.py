"""Customer JWT issuance and verification (PRD 7.5)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import jwt
import pytest

from supportpilot.app.auth import (
    ALGORITHM,
    AUDIENCE,
    ISSUER,
    AuthError,
    decode_customer_token,
    issue_customer_token,
)
from supportpilot.config import Settings

CUSTOMER_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")
NOW = datetime.now(UTC).replace(microsecond=0)


@pytest.fixture
def settings() -> Settings:
    return Settings(env="ci")


@pytest.mark.req("FR-01")
def test_issue_and_decode_round_trip(settings: Settings) -> None:
    token, expires_at = issue_customer_token(settings, CUSTOMER_ID, now=NOW)
    assert expires_at == NOW + timedelta(minutes=settings.jwt_ttl_minutes)

    principal = decode_customer_token(settings, token, now=NOW)
    assert principal.customer_id == CUSTOMER_ID
    assert principal.role == "customer"
    assert principal.expires_at == expires_at


def test_expired_token_is_rejected(settings: Settings) -> None:
    token, _ = issue_customer_token(
        settings,
        CUSTOMER_ID,
        now=datetime.now(UTC) - timedelta(minutes=settings.jwt_ttl_minutes + 1),
    )
    with pytest.raises(AuthError):
        decode_customer_token(settings, token)


def test_tampered_token_is_rejected(settings: Settings) -> None:
    token, _ = issue_customer_token(settings, CUSTOMER_ID)
    with pytest.raises(AuthError):
        decode_customer_token(settings, token[:-2] + "xx")


def test_missing_token_is_rejected(settings: Settings) -> None:
    with pytest.raises(AuthError):
        decode_customer_token(settings, "")


def test_wrong_role_is_rejected(settings: Settings) -> None:
    now = datetime.now(UTC)
    token = jwt.encode(
        {
            "sub": str(CUSTOMER_ID),
            "role": "admin",
            "iss": ISSUER,
            "aud": AUDIENCE,
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=5)).timestamp()),
        },
        settings.jwt_secret.get_secret_value(),
        algorithm=ALGORITHM,
    )
    with pytest.raises(AuthError):
        decode_customer_token(settings, token)


def test_wrong_audience_is_rejected(settings: Settings) -> None:
    now = datetime.now(UTC)
    token = jwt.encode(
        {
            "sub": str(CUSTOMER_ID),
            "role": "customer",
            "iss": ISSUER,
            "aud": "someone-else",
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=5)).timestamp()),
        },
        settings.jwt_secret.get_secret_value(),
        algorithm=ALGORITHM,
    )
    with pytest.raises(AuthError):
        decode_customer_token(settings, token)


def test_non_uuid_subject_is_rejected(settings: Settings) -> None:
    now = datetime.now(UTC)
    token = jwt.encode(
        {
            "sub": "not-a-uuid",
            "role": "customer",
            "iss": ISSUER,
            "aud": AUDIENCE,
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=5)).timestamp()),
        },
        settings.jwt_secret.get_secret_value(),
        algorithm=ALGORITHM,
    )
    with pytest.raises(AuthError):
        decode_customer_token(settings, token)
