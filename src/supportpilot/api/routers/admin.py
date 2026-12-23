"""Admin login and escalation queue endpoints (PRD 6.5, 9.2; FR-36).

Phase 6 ships the minimal authorization path needed for escalations: a demo
``AdminUser`` signs in with email and Argon2id-verified password and receives a
short-lived admin JWT (separate audience and signing secret). A customer token on
these routes returns 403. The full admin console/session flow remains Phase 8.
"""

from __future__ import annotations

import tempfile
import uuid
from datetime import datetime
from decimal import Decimal
from pathlib import Path as FilePath
from typing import Annotated, Literal, cast

from fastapi import APIRouter, File, Form, Path, Query, Request, Response, UploadFile, status

from supportpilot.api.deps import (
    AdminDep,
    AdminWriterDep,
    CacheBackendDep,
    EscalationServiceDep,
    EvalStoreDep,
    IngestServiceDep,
    KbReloaderDep,
    KbStoreDep,
    RateLimiterDep,
    SettingsDep,
    StoreDep,
    VectorIndexDep,
    enforce_rate_limit,
)
from supportpilot.api.errors import Problem
from supportpilot.api.schemas import (
    AdminLoginOut,
    AdminLoginRequest,
    AdminMessageListOut,
    AdminOut,
    EscalationListOut,
    EscalationOut,
    EscalationReplyRequest,
    EscalationResolveRequest,
    EvalCaseResultOut,
    EvalRunDetailOut,
    EvalRunListOut,
    EvalRunSummaryOut,
    KbDocumentListOut,
    KbDocumentOut,
    KbReindexOut,
    MessageOut,
    RunChunkOut,
    RunDetailOut,
    RunListOut,
    RunScoresOut,
    RunStepOut,
    RunSummaryOut,
    RunToolCallOut,
)
from supportpilot.app.auth import issue_admin_token
from supportpilot.app.security.sanitize import SanitizeError
from supportpilot.domain.chat import (
    EscalationView,
    InvalidCursorError,
    MessageView,
    RunChunkView,
    RunDetailView,
    RunSummaryView,
)
from supportpilot.domain.escalation import (
    AdminIdentity,
    EscalationConflictError,
    EscalationForbiddenError,
    EscalationNotFoundError,
)
from supportpilot.domain.evals import EvalRunDetailView, EvalRunSummaryView
from supportpilot.domain.retrieval import KbDocumentSummary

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


def _money(value: Decimal) -> str:
    return format(value, ".6f")


def _run_summary_out(view: RunSummaryView) -> RunSummaryOut:
    return RunSummaryOut(
        id=view.id,
        conversation_id=view.conversation_id,
        status=view.status,
        intent=view.intent,
        confidence=view.confidence,
        sentiment=view.sentiment,
        escalated=view.escalated,
        latency_ms=view.latency_ms,
        ttft_ms=view.ttft_ms,
        prompt_tokens=view.prompt_tokens,
        completion_tokens=view.completion_tokens,
        cost_usd_shadow=_money(view.cost_usd_shadow),
        config_hash=view.config_hash,
        langfuse_trace_id=view.langfuse_trace_id,
        error_code=view.error_code,
        started_at=view.started_at,
        ended_at=view.ended_at,
    )


def _chunk_out(view: RunChunkView) -> RunChunkOut:
    return RunChunkOut(
        chunk_id=view.chunk_id,
        title=view.title,
        heading_path=view.heading_path,
        source_path=view.source_path,
        text=view.text,
        score=view.score,
        fused_score=view.fused_score,
        dense_score=view.dense_score,
        keyword_score=view.keyword_score,
    )


def _run_detail_out(view: RunDetailView) -> RunDetailOut:
    summary = _run_summary_out(view)
    return RunDetailOut(
        **summary.model_dump(),
        steps=[
            RunStepOut(
                ordinal=step.ordinal,
                node=step.node,
                duration_ms=step.duration_ms,
                payload=step.payload,
            )
            for step in view.steps
        ],
        tool_calls=[
            RunToolCallOut(
                tool_name=call.tool_name,
                outcome=call.outcome,
                duration_ms=call.duration_ms,
                deny_reason=call.deny_reason,
                args_masked=call.args_masked,
                result_masked=call.result_masked,
            )
            for call in view.tool_calls
        ],
        chunks=[_chunk_out(chunk) for chunk in view.chunks],
        scores=RunScoresOut(
            c_intent=view.scores.c_intent,
            c_evidence=view.scores.c_evidence,
            c_verify=view.scores.c_verify,
            combined=view.scores.combined,
        ),
    )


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
        identity.role if identity.role in {"admin", "read_only"} else "read_only",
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


RunStatusFilter = Literal["running", "completed", "escalated", "failed", "blocked"]


@router.get("/runs", response_model=RunListOut)
async def list_runs(
    admin: AdminDep,
    store: StoreDep,
    limiter: RateLimiterDep,
    settings: SettingsDep,
    run_status: Annotated[RunStatusFilter | None, Query(alias="status")] = None,
    intent: Annotated[str | None, Query(max_length=40)] = None,
    escalated: bool | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    cursor: Annotated[str | None, Query(max_length=512)] = None,
) -> RunListOut:
    await enforce_rate_limit(
        limiter,
        f"admin_runs:{admin.admin_id}",
        limit=settings.admin_runs_rate_limit_per_min,
    )
    try:
        views, next_cursor = await store.list_runs(
            status=run_status,
            intent=intent,
            escalated=escalated,
            since=since,
            until=until,
            limit=limit,
            cursor=cursor,
        )
    except InvalidCursorError as exc:
        raise Problem(
            422,
            "Invalid cursor",
            type_slug="invalid-cursor",
            detail="The pagination cursor is invalid.",
        ) from exc
    return RunListOut(
        items=[_run_summary_out(view) for view in views],
        next_cursor=next_cursor,
    )


@router.get("/runs/{run_id}", response_model=RunDetailOut)
async def get_run(
    run_id: Annotated[uuid.UUID, Path()],
    admin: AdminDep,
    store: StoreDep,
    limiter: RateLimiterDep,
    settings: SettingsDep,
) -> RunDetailOut:
    await enforce_rate_limit(
        limiter,
        f"admin_run_detail:{admin.admin_id}",
        limit=settings.admin_runs_rate_limit_per_min,
    )
    view = await store.get_run(run_id)
    if view is None:
        raise Problem(404, "Not found", type_slug="run-not-found", detail="Run not found.")
    return _run_detail_out(view)


@router.get("/escalations", response_model=EscalationListOut)
async def list_escalations(
    admin: AdminDep,
    service: EscalationServiceDep,
    limiter: RateLimiterDep,
    settings: SettingsDep,
    escalation_status: Annotated[
        Literal["open", "claimed", "resolved"] | None,
        Query(alias="status"),
    ] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> EscalationListOut:
    await enforce_rate_limit(
        limiter,
        f"admin_escalations:{admin.admin_id}",
        limit=settings.admin_escalations_rate_limit_per_min,
    )
    views = await service.list_escalations(status=escalation_status, limit=limit)
    return EscalationListOut(items=[_escalation_out(view) for view in views])


@router.post("/escalations/{escalation_id}/claim", response_model=EscalationOut)
async def claim_escalation(
    escalation_id: Annotated[uuid.UUID, Path()],
    admin: AdminWriterDep,
    service: EscalationServiceDep,
    limiter: RateLimiterDep,
    settings: SettingsDep,
) -> EscalationOut:
    await enforce_rate_limit(
        limiter,
        f"admin_escalation_claim:{admin.admin_id}",
        limit=settings.admin_escalation_writes_rate_limit_per_min,
    )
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
    limiter: RateLimiterDep,
    settings: SettingsDep,
) -> MessageOut:
    await enforce_rate_limit(
        limiter,
        f"admin_escalation_reply:{admin.admin_id}",
        limit=settings.admin_escalation_writes_rate_limit_per_min,
    )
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
    limiter: RateLimiterDep,
    settings: SettingsDep,
) -> EscalationOut:
    await enforce_rate_limit(
        limiter,
        f"admin_escalation_resolve:{admin.admin_id}",
        limit=settings.admin_escalation_writes_rate_limit_per_min,
    )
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


def _kb_document_out(doc: KbDocumentSummary) -> KbDocumentOut:
    return KbDocumentOut(
        id=doc.id,
        source_path=doc.source_path,
        title=doc.title,
        version=doc.version,
        status=doc.status,
        chunk_count=doc.chunk_count,
        content_hash=doc.content_hash,
        created_at=doc.created_at,
    )


def _eval_summary_out(run: EvalRunSummaryView) -> EvalRunSummaryOut:
    return EvalRunSummaryOut(
        id=run.id,
        suite=run.suite,
        dataset_version=run.dataset_version,
        config_hash=run.config_hash,
        git_sha=run.git_sha,
        status=run.status,
        summary=run.summary,
        started_at=run.started_at,
        ended_at=run.ended_at,
    )


def _eval_detail_out(run: EvalRunDetailView) -> EvalRunDetailOut:
    base = _eval_summary_out(run)
    return EvalRunDetailOut(
        **base.model_dump(),
        results=[
            EvalCaseResultOut(
                case_id=item.case_id,
                metric=item.metric,
                score=item.score,
                passed=item.passed,
                detail=item.detail,
            )
            for item in run.results
        ],
    )


@router.get("/conversations/{conversation_id}/messages", response_model=AdminMessageListOut)
async def list_conversation_messages(
    conversation_id: Annotated[uuid.UUID, Path()],
    admin: AdminDep,
    service: EscalationServiceDep,
    limiter: RateLimiterDep,
    settings: SettingsDep,
) -> AdminMessageListOut:
    await enforce_rate_limit(
        limiter,
        f"admin_conv_messages:{admin.admin_id}",
        limit=settings.admin_escalations_rate_limit_per_min,
    )
    messages = await service.list_conversation_messages(conversation_id)
    if messages is None:
        raise Problem(404, "Not found", type_slug="conversation-not-found")
    return AdminMessageListOut(items=[_message_out(message) for message in messages])


@router.get("/kb/documents", response_model=KbDocumentListOut)
async def list_kb_documents(
    admin: AdminDep,
    kb_store: KbStoreDep,
    limiter: RateLimiterDep,
    settings: SettingsDep,
    doc_status: Annotated[Literal["active", "archived"] | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
) -> KbDocumentListOut:
    await enforce_rate_limit(
        limiter,
        f"admin_kb_read:{admin.admin_id}",
        limit=settings.admin_runs_rate_limit_per_min,
    )
    docs = await kb_store.list_documents(status=doc_status, limit=limit)
    return KbDocumentListOut(items=[_kb_document_out(doc) for doc in docs])


@router.post(
    "/kb/documents",
    status_code=status.HTTP_201_CREATED,
    response_model=KbDocumentOut,
)
async def upload_kb_document(
    admin: AdminWriterDep,
    kb_store: KbStoreDep,
    ingest_service: IngestServiceDep,
    cache: CacheBackendDep,
    kb_reloader: KbReloaderDep,
    limiter: RateLimiterDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File()],
    source_path: Annotated[str | None, Form(max_length=256)] = None,
) -> KbDocumentOut:
    await enforce_rate_limit(
        limiter,
        f"admin_kb_write:{admin.admin_id}",
        limit=settings.admin_escalation_writes_rate_limit_per_min,
    )
    safe_name = FilePath((file.filename or "upload.md").replace("\\", "/")).name
    if not safe_name or safe_name in {".", ".."}:
        raise Problem(
            422,
            "Invalid filename",
            type_slug="validation-failed",
            detail="Uploaded file must have a valid filename.",
        )
    normalized_source = (source_path or f"kb/{safe_name}").replace("\\", "/").strip().lstrip("/")
    if not normalized_source or ".." in normalized_source.split("/") or "//" in normalized_source:
        raise Problem(
            422,
            "Invalid source_path",
            type_slug="validation-failed",
            detail="source_path must be a clean relative path without '..'.",
        )
    raw_bytes = await file.read(settings.max_upload_bytes + 1)
    if len(raw_bytes) > settings.max_upload_bytes:
        raise Problem(
            422,
            "File too large",
            type_slug="ingest-rejected",
            detail="Uploaded file exceeds max_upload_bytes.",
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_file = FilePath(tmpdir) / safe_name
        tmp_file.write_bytes(raw_bytes)
        result = await ingest_service.ingest_path(tmp_file, source_path=normalized_source)

    if result.action == "rejected" or result.document_id is None:
        raise Problem(
            422,
            "Document rejected",
            type_slug="ingest-rejected",
            detail=f"Document rejected: {result.reason or 'invalid_document'}",
        )

    if kb_reloader is not None:
        await kb_reloader()
    elif cache is not None:
        await cache.invalidate_faq()

    stored = await kb_store.get_document(result.document_id)
    if stored is None:
        raise Problem(404, "Not found", type_slug="kb-document-not-found")
    return _kb_document_out(stored)


@router.delete("/kb/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def archive_kb_document(
    document_id: Annotated[uuid.UUID, Path()],
    admin: AdminWriterDep,
    kb_store: KbStoreDep,
    vector_index: VectorIndexDep,
    cache: CacheBackendDep,
    kb_reloader: KbReloaderDep,
    limiter: RateLimiterDep,
    settings: SettingsDep,
) -> Response:
    await enforce_rate_limit(
        limiter,
        f"admin_kb_write:{admin.admin_id}",
        limit=settings.admin_escalation_writes_rate_limit_per_min,
    )
    existing = await kb_store.get_document(document_id)
    if existing is None:
        raise Problem(404, "Not found", type_slug="kb-document-not-found")
    chunk_ids = await kb_store.archive_document(document_id)
    if chunk_ids:
        await vector_index.delete(chunk_ids)
    if kb_reloader is not None:
        await kb_reloader()
    elif cache is not None:
        await cache.invalidate_faq()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/kb/reindex", response_model=KbReindexOut)
async def reindex_kb(
    admin: AdminWriterDep,
    ingest_service: IngestServiceDep,
    cache: CacheBackendDep,
    kb_reloader: KbReloaderDep,
    limiter: RateLimiterDep,
    settings: SettingsDep,
) -> KbReindexOut:
    await enforce_rate_limit(
        limiter,
        f"admin_kb_write:{admin.admin_id}",
        limit=settings.admin_escalation_writes_rate_limit_per_min,
    )
    result = await ingest_service.reindex_all()
    if kb_reloader is not None:
        await kb_reloader()
    elif cache is not None:
        await cache.invalidate_faq()
    return KbReindexOut(status="ok", chunks=result.chunks)


@router.get("/evals", response_model=EvalRunListOut)
async def list_eval_runs(
    admin: AdminDep,
    eval_store: EvalStoreDep,
    limiter: RateLimiterDep,
    settings: SettingsDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> EvalRunListOut:
    await enforce_rate_limit(
        limiter,
        f"admin_evals:{admin.admin_id}",
        limit=settings.admin_runs_rate_limit_per_min,
    )
    runs = await eval_store.list_eval_runs(limit=limit)
    return EvalRunListOut(items=[_eval_summary_out(run) for run in runs])


@router.get("/evals/{eval_run_id}", response_model=EvalRunDetailOut)
async def get_eval_run(
    eval_run_id: Annotated[uuid.UUID, Path()],
    admin: AdminDep,
    eval_store: EvalStoreDep,
    limiter: RateLimiterDep,
    settings: SettingsDep,
) -> EvalRunDetailOut:
    await enforce_rate_limit(
        limiter,
        f"admin_evals:{admin.admin_id}",
        limit=settings.admin_runs_rate_limit_per_min,
    )
    run = await eval_store.get_eval_run(eval_run_id)
    if run is None:
        raise Problem(404, "Not found", type_slug="eval-run-not-found")
    return _eval_detail_out(run)
