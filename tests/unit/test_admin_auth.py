"""Admin session JWT, dependency authorization, passwords and rate limits (PRD 6.5, 7.5, 9.2)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
import pytest
from starlette.requests import Request

from supportpilot.adapters.rate_limit import RedisRateLimiter
from supportpilot.api.deps import enforce_rate_limit, get_admin, get_admin_writer
from supportpilot.api.errors import Problem
from supportpilot.app.auth import (
    ADMIN_AUDIENCE,
    ALGORITHM,
    ISSUER,
    AdminPrincipal,
    AuthError,
    decode_admin_token,
    decode_customer_token,
    issue_admin_token,
    issue_customer_token,
)
from supportpilot.app.security.passwords import hash_password, verify_password
from supportpilot.app.security.rate_limit import InMemoryRateLimiter
from supportpilot.config import Settings

ADMIN_ID = uuid.UUID("22222222-2222-2222-2222-222222222222")
CUSTOMER_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")
NOW = datetime.now(UTC).replace(microsecond=0)


@pytest.fixture
def settings() -> Settings:
    return Settings(
        env="ci",
        jwt_secret="customer-test-secret-that-is-long-enough",  # noqa: S106 - test secret
        admin_session_secret="admin-session-test-secret-long-enough",  # noqa: S106 - test secret
    )


def request_with(authorization: str | None) -> Request:
    headers: list[tuple[bytes, bytes]] = []
    if authorization is not None:
        headers.append((b"authorization", authorization.encode()))
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/v1/admin/escalations",
            "headers": headers,
            "query_string": b"",
        }
    )


# ---------------------------------------------------------------------------
# Admin JWT
# ---------------------------------------------------------------------------
def test_admin_token_round_trip(settings: Settings) -> None:
    token, expires_at = issue_admin_token(settings, ADMIN_ID, role="read_only", now=NOW)
    assert expires_at == NOW + timedelta(minutes=settings.admin_session_ttl_minutes)

    principal = decode_admin_token(settings, token, now=NOW)
    assert principal.admin_id == ADMIN_ID
    assert principal.role == "read_only"
    assert principal.expires_at == expires_at


def test_expired_admin_token_is_rejected(settings: Settings) -> None:
    token, _ = issue_admin_token(
        settings,
        ADMIN_ID,
        now=datetime.now(UTC) - timedelta(minutes=settings.admin_session_ttl_minutes + 1),
    )
    with pytest.raises(AuthError):
        decode_admin_token(settings, token)


def test_admin_token_requires_admin_secret_and_audience(settings: Settings) -> None:
    # Signed with the customer secret: rejected.
    now = datetime.now(UTC)
    payload = {
        "sub": str(ADMIN_ID),
        "role": "admin",
        "iss": ISSUER,
        "aud": ADMIN_AUDIENCE,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=5)).timestamp()),
    }
    wrong_secret = jwt.encode(payload, settings.jwt_secret.get_secret_value(), algorithm=ALGORITHM)
    with pytest.raises(AuthError):
        decode_admin_token(settings, wrong_secret)

    wrong_audience = jwt.encode(
        {**payload, "aud": "someone-else"},
        settings.admin_session_secret.get_secret_value(),
        algorithm=ALGORITHM,
    )
    with pytest.raises(AuthError):
        decode_admin_token(settings, wrong_audience)

    unknown_role = jwt.encode(
        {**payload, "role": "owner"},
        settings.admin_session_secret.get_secret_value(),
        algorithm=ALGORITHM,
    )
    with pytest.raises(AuthError):
        decode_admin_token(settings, unknown_role)


def test_customer_and_admin_tokens_are_not_interchangeable(settings: Settings) -> None:
    customer_token, _ = issue_customer_token(settings, CUSTOMER_ID)
    admin_token, _ = issue_admin_token(settings, ADMIN_ID)

    with pytest.raises(AuthError):
        decode_admin_token(settings, customer_token)
    with pytest.raises(AuthError):
        decode_customer_token(settings, admin_token)


# ---------------------------------------------------------------------------
# Dependencies: admin role, 401 vs 403 (PRD 9.4)
# ---------------------------------------------------------------------------
async def test_admin_dependency_missing_or_invalid_token_is_401(settings: Settings) -> None:
    for header in (None, "Basic abc", "Bearer ", "Bearer not-a-jwt"):
        with pytest.raises(Problem) as caught:
            await get_admin(request_with(header), settings)
        assert caught.value.status == 401
        assert caught.value.type_slug == "unauthorized"
        assert caught.value.headers.get("WWW-Authenticate") == "Bearer"


async def test_customer_token_on_admin_route_is_403(settings: Settings) -> None:
    token, _ = issue_customer_token(settings, CUSTOMER_ID)
    with pytest.raises(Problem) as caught:
        await get_admin(request_with(f"Bearer {token}"), settings)
    assert caught.value.status == 403
    assert caught.value.type_slug == "forbidden"


async def test_admin_token_is_accepted(settings: Settings) -> None:
    token, _ = issue_admin_token(settings, ADMIN_ID)
    principal = await get_admin(request_with(f"Bearer {token}"), settings)
    assert principal.admin_id == ADMIN_ID
    assert principal.role == "admin"


async def test_read_only_admin_cannot_write() -> None:
    reader = AdminPrincipal(admin_id=ADMIN_ID, role="read_only", expires_at=NOW)
    with pytest.raises(Problem) as caught:
        await get_admin_writer(reader)
    assert caught.value.status == 403
    assert caught.value.detail == "This admin role is read-only."

    writer = AdminPrincipal(admin_id=ADMIN_ID, role="admin", expires_at=NOW)
    assert await get_admin_writer(writer) == writer


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------
async def test_in_memory_rate_limiter_slides_the_window() -> None:
    now = [0.0]
    limiter = InMemoryRateLimiter(clock=lambda: now[0])

    assert await limiter.hit("k", limit=2, window_s=60)
    now[0] = 10.0
    assert await limiter.hit("k", limit=2, window_s=60)
    now[0] = 20.0
    assert not await limiter.hit("k", limit=2, window_s=60)

    # The first event leaves the window at t=60; the second at t=70.
    now[0] = 61.0
    assert await limiter.hit("k", limit=2, window_s=60)
    assert not await limiter.hit("k", limit=2, window_s=60)
    # Different keys are independent.
    assert await limiter.hit("other", limit=2, window_s=60)


async def test_enforce_rate_limit_raises_problem_429() -> None:
    limiter = InMemoryRateLimiter()
    await enforce_rate_limit(limiter, "login:1.2.3.4", limit=2, window_s=60)
    await enforce_rate_limit(limiter, "login:1.2.3.4", limit=2, window_s=60)

    with pytest.raises(Problem) as caught:
        await enforce_rate_limit(limiter, "login:1.2.3.4", limit=2, window_s=60)
    assert caught.value.status == 429
    assert caught.value.type_slug == "rate-limited"
    assert caught.value.headers == {"Retry-After": "60"}


async def test_enforce_rate_limit_fails_open_when_store_is_down() -> None:
    class BrokenLimiter:
        async def hit(self, key: str, *, limit: int, window_s: int = 60) -> bool:
            raise ConnectionError("redis down")

    await enforce_rate_limit(BrokenLimiter(), "updates:1", limit=1)


class FakeRedis:
    def __init__(self, result: int = 1) -> None:
        self.result = result
        self.calls: list[tuple[Any, ...]] = []

    async def eval(self, script: str, numkeys: int, *args: Any) -> int:
        self.calls.append((script, numkeys, *args))
        return self.result


async def test_redis_rate_limiter_uses_atomic_sliding_window() -> None:
    redis = FakeRedis(result=0)
    limiter = RedisRateLimiter(redis, key_prefix="sp:test:", clock=lambda: 100.5)

    assert not await limiter.hit("updates:abc", limit=30, window_s=60)
    script, numkeys, key, now, window, limit, member = redis.calls[-1]
    assert "ZREMRANGEBYSCORE" in script
    assert numkeys == 1
    assert key == "sp:test:updates:abc"
    assert (now, window, limit) == ("100.5", "60", "30")
    assert member.startswith("100.5:")

    # limit <= 0 disables the check and never touches Redis.
    assert await limiter.hit("disabled", limit=0)
    assert len(redis.calls) == 1


# ---------------------------------------------------------------------------
# Argon2id passwords
# ---------------------------------------------------------------------------
def test_password_hash_is_argon2id_and_verifies() -> None:
    hashed = hash_password("supportpilot-demo")
    assert hashed.startswith("$argon2id$")
    assert "supportpilot-demo" not in hashed
    assert verify_password(hashed, "supportpilot-demo") is True
    assert verify_password(hashed, "wrong-password") is False
    assert verify_password(hashed, "") is False
    assert verify_password("", "supportpilot-demo") is False
    assert verify_password("not-a-hash", "supportpilot-demo") is False
    assert hash_password("one") != hash_password("one")


def test_empty_password_cannot_be_hashed() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        hash_password("")
