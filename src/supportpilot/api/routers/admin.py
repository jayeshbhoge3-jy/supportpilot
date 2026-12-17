"""Admin login and escalation queue endpoints (PRD 6.5, 9.2; FR-36).

Phase 6 ships the minimal authorization path needed for escalations: a demo
``AdminUser`` signs in with email and Argon2id-verified password and receives a
short-lived admin JWT (separate audience and signing secret). A customer token on
these routes returns 403. The full admin console/session flow remains Phase 8.
"""

from __future__ import annotations

import uuid
from typing import Annotated, Literal, cast

from fastapi import APIRouter, Path, Query, Request, Response, status

from supportpilot.api.deps import (
    AdminDep,
    AdminWriterDep,
    EscalationServiceDep,
    RateLimiterDep,
    SettingsDep,
    enforce_rate_limit,
)
from supportpilot.api.errors import Problem
from supportpilot.api.schemas import (
    AdminLoginOut,
    AdminLoginRequest,
    AdminOut,
    EscalationListOut,
    EscalationOut,
    EscalationReplyRequest,
    EscalationResolveRequest,
    MessageOut,
)
from supportpilot.app.auth import issue_admin_token
from supportpilot.app.security.sanitize import SanitizeError
from supportpilot.domain.chat import EscalationView, MessageView
from supportpilot.domain.escalation import (
    AdminIdentity,
    EscalationConflictError,
    EscalationForbiddenError,
    EscalationNotFoundError,
)

router = APIRouter(prefix="/v1/admin", tags=["admin"])


def _admin_out(identity: AdminIdentity) -> AdminOut:
    return AdminOut(
        id=identity.id,
        email=identity.email,
        display_name=identity.display_name,
        role=identity.role,
    )


def _escalation_out(view: EscalationView) -> EscalationOut:
    if view.conversation_id is None:
        raise Problem(500, "Internal server error", type_slug="internal-error")
    return EscalationOut(
        id=view.id,
        conversation_id=view.conversation_id,
        run_id=view.run_id,
        reason_code=view.reason_code,
        summary=view.summary,
        status=view.status,
        assigned_admin=view.assigned_admin,
        claimed_at=view.claimed_at,
        resolved_at=view.resolved_at,
        resolution_note=view.resolution_note,
        created_at=view.created_at,
    )


def _message_out(view: MessageView) -> MessageOut:
    return MessageOut(
        id=view.id,
        role=view.role,
        content=view.content,
        citations=list(view.citations),
        run_id=view.run_id,
        created_at=view.created_at,
    )


def _escalation_problem(exc: Exception) -> Problem:
    if isinstance(exc, EscalationNotFoundError):
        return Problem(404, "Not found", type_slug="escalation-not-found")
    if isinstance(exc, EscalationConflictError):
        return Problem(409, "Conflict", type_slug="escalation-conflict", detail=str(exc))
    if isinstance(exc, EscalationForbiddenError):
        return Problem(403, "Forbidden", type_slug="forbidden", detail=str(exc))
    raise exc


@router.post("/login", response_model=AdminLoginOut)
async def admin_login(
    body: AdminLoginRequest,
    request: Request,
    settings: SettingsDep,
    limiter: RateLimiterDep,
    service: EscalationServiceDep,
) -> AdminLoginOut:
    client_ip = request.client.host if request.client is not None else "unknown"
    await enforce_rate_limit(
        limiter,
        f"admin_login:{client_ip}",
        limit=settings.admin_login_rate_limit_per_min,
    )
    identity = await service.authenticate(body.email, body.password)
    if identity is None:
        raise Problem(
            401,
            "Unauthorized",
            type_slug="invalid-credentials",
            detail="Email or password is incorrect.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    role = cast(
        Literal["admin", "read_only"],
        identity.role if identity.role in {"admin", "read_only"} else "admin",
    )
    token, expires_at = issue_admin_token(settings, identity.id, role=role)
    return AdminLoginOut(
        access_token=token,
        expires_at=expires_at,
        admin=_admin_out(identity),
    )


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def admin_logout(admin: AdminDep) -> Response:
    # Stateless JWT: the browser drops the token. The dependency still verifies
    # it so logout with an invalid/expired token is a 401 like every admin route.
    del admin
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/escalations", response_model=EscalationListOut)
async def list_escalations(
    admin: AdminDep,
    service: EscalationServiceDep,
    escalation_status: Annotated[
        Literal["open", "claimed", "resolved"] | None,
        Query(alias="status"),
    ] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> EscalationListOut:
    del admin
    views = await service.list_escalations(status=escalation_status, limit=limit)
    return EscalationListOut(items=[_escalation_out(view) for view in views])


@router.post("/escalations/{escalation_id}/claim", response_model=EscalationOut)
async def claim_escalation(
    escalation_id: Annotated[uuid.UUID, Path()],
    admin: AdminWriterDep,
    service: EscalationServiceDep,
) -> EscalationOut:
    try:
        view = await service.claim(escalation_id, admin.admin_id)
    except (EscalationNotFoundError, EscalationConflictError, EscalationForbiddenError) as exc:
        raise _escalation_problem(exc) from exc
    return _escalation_out(view)


@router.post("/escalations/{escalation_id}/reply", response_model=MessageOut)
async def reply_to_escalation(
    escalation_id: Annotated[uuid.UUID, Path()],
    body: EscalationReplyRequest,
    admin: AdminWriterDep,
    service: EscalationServiceDep,
) -> MessageOut:
    try:
        message = await service.reply(escalation_id, admin.admin_id, body.message)
    except SanitizeError as exc:
        raise Problem(
            422,
            "Validation failed",
            type_slug="validation-failed",
            detail="The message contains no usable text.",
        ) from exc
    except (EscalationNotFoundError, EscalationConflictError, EscalationForbiddenError) as exc:
        raise _escalation_problem(exc) from exc
    return _message_out(message)


@router.post("/escalations/{escalation_id}/resolve", response_model=EscalationOut)
async def resolve_escalation(
    escalation_id: Annotated[uuid.UUID, Path()],
    body: EscalationResolveRequest,
    admin: AdminWriterDep,
    service: EscalationServiceDep,
) -> EscalationOut:
    try:
        view = await service.resolve(escalation_id, admin.admin_id, body.note)
    except SanitizeError as exc:
        raise Problem(
            422,
            "Validation failed",
            type_slug="validation-failed",
            detail="The note contains no usable text.",
        ) from exc
    except (EscalationNotFoundError, EscalationConflictError, EscalationForbiddenError) as exc:
        raise _escalation_problem(exc) from exc
    return _escalation_out(view)
