"""Shared FastAPI dependencies."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Annotated

from fastapi import Depends, Request

from supportpilot.api.errors import Problem
from supportpilot.app.auth import (
    AdminPrincipal,
    AuthError,
    Principal,
    decode_admin_token,
    decode_customer_token,
)
from supportpilot.app.retrieval.ingest import IngestService
from supportpilot.app.security.rate_limit import RateLimiter
from supportpilot.app.services.chat_service import ChatService
from supportpilot.app.services.escalation_service import EscalationService
from supportpilot.config import Settings
from supportpilot.logging import get_logger
from supportpilot.ports.cache import CacheBackend
from supportpilot.ports.chat import ChatStore
from supportpilot.ports.evals import EvalStore
from supportpilot.ports.retrieval import KbStore, VectorIndex

log = get_logger(__name__)


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings  # type: ignore[no-any-return]


def get_store(request: Request) -> ChatStore:
    return request.app.state.chat_store  # type: ignore[no-any-return]


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat_service  # type: ignore[no-any-return]


def get_kb_store(request: Request) -> KbStore:
    return request.app.state.kb_store  # type: ignore[no-any-return]


def get_escalation_service(request: Request) -> EscalationService:
    return request.app.state.escalation_service  # type: ignore[no-any-return]


def get_rate_limiter(request: Request) -> RateLimiter:
    return request.app.state.rate_limiter  # type: ignore[no-any-return]


def get_eval_store(request: Request) -> EvalStore:
    return request.app.state.eval_store  # type: ignore[no-any-return]


def get_ingest_service(request: Request) -> IngestService:
    return request.app.state.ingest_service  # type: ignore[no-any-return]


def get_vector_index(request: Request) -> VectorIndex:
    return request.app.state.vector_index  # type: ignore[no-any-return]


def get_cache_backend(request: Request) -> CacheBackend | None:
    return getattr(request.app.state, "cache", None)


def get_kb_reloader(request: Request) -> Callable[[], Awaitable[None]] | None:
    return getattr(request.app.state, "reload_keyword_index", None)


SettingsDep = Annotated[Settings, Depends(get_settings_dep)]
StoreDep = Annotated[ChatStore, Depends(get_store)]
ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
KbStoreDep = Annotated[KbStore, Depends(get_kb_store)]
EscalationServiceDep = Annotated[EscalationService, Depends(get_escalation_service)]
RateLimiterDep = Annotated[RateLimiter, Depends(get_rate_limiter)]
EvalStoreDep = Annotated[EvalStore, Depends(get_eval_store)]
IngestServiceDep = Annotated[IngestService, Depends(get_ingest_service)]
VectorIndexDep = Annotated[VectorIndex, Depends(get_vector_index)]
CacheBackendDep = Annotated[CacheBackend | None, Depends(get_cache_backend)]
KbReloaderDep = Annotated[Callable[[], Awaitable[None]] | None, Depends(get_kb_reloader)]


async def enforce_rate_limit(
    limiter: RateLimiter,
    key: str,
    *,
    limit: int,
    window_s: int = 60,
) -> None:
    """Raise a 429 problem when the limit is exceeded; fail open if Redis is down."""
    try:
        allowed = await limiter.hit(key, limit=limit, window_s=window_s)
    except Exception as exc:
        log.warning("rate_limiter_unavailable", error=type(exc).__name__)
        return
    if not allowed:
        raise Problem(
            429,
            "Too many requests",
            type_slug="rate-limited",
            detail="Too many requests. Please slow down.",
            headers={"Retry-After": str(window_s)},
        )


async def get_principal(request: Request, settings: SettingsDep) -> Principal:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise Problem(
            401,
            "Unauthorized",
            type_slug="unauthorized",
            detail="A bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        return decode_customer_token(settings, token.strip())
    except AuthError as exc:
        raise Problem(
            401,
            "Unauthorized",
            type_slug="unauthorized",
            detail="The token is invalid or expired.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


PrincipalDep = Annotated[Principal, Depends(get_principal)]


async def get_admin(request: Request, settings: SettingsDep) -> AdminPrincipal:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise Problem(
            401,
            "Unauthorized",
            type_slug="unauthorized",
            detail="A bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    raw_token = token.strip()
    try:
        return decode_admin_token(settings, raw_token)
    except AuthError:
        # A valid customer token is authenticated for the wrong role: 403, not 401
        # (PRD 9.4). Anything else stays unauthorized.
        try:
            decode_customer_token(settings, raw_token)
        except AuthError as exc:
            raise Problem(
                401,
                "Unauthorized",
                type_slug="unauthorized",
                detail="The token is invalid or expired.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc
        raise Problem(
            403,
            "Forbidden",
            type_slug="forbidden",
            detail="Admin access is required.",
        ) from None


AdminDep = Annotated[AdminPrincipal, Depends(get_admin)]


async def get_admin_writer(admin: AdminDep) -> AdminPrincipal:
    if admin.role != "admin":
        raise Problem(
            403,
            "Forbidden",
            type_slug="forbidden",
            detail="This admin role is read-only.",
        )
    return admin


AdminWriterDep = Annotated[AdminPrincipal, Depends(get_admin_writer)]
