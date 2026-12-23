"""Background arq worker job definitions (PRD 8.3, 11.4, Phase 11)."""

from __future__ import annotations

import importlib
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select

from supportpilot.adapters.db.eval_store import DbEvalStore
from supportpilot.adapters.db.models import (
    AdminUser,
    AgentRun,
    AuditLog,
    Confirmation,
    Conversation,
    Customer,
    Escalation,
    IdempotencyKey,
    Message,
    Order,
    OrderItem,
    PolicyRule,
    Refund,
    Ticket,
)
from supportpilot.adapters.db.session import create_engine, create_session_factory
from supportpilot.adapters.retrieval import (
    ChromaVectorIndex,
    DbKbStore,
    FastEmbedEmbedder,
    RedisKbNotifier,
)
from supportpilot.app.agent.prompts import config_fingerprint
from supportpilot.app.personas import PERSONAS
from supportpilot.app.retrieval import IngestService
from supportpilot.app.security.passwords import hash_password
from supportpilot.config import Settings, get_settings
from supportpilot.domain.evals import EvalCaseResultView
from supportpilot.domain.policy import POLICY_RULES
from supportpilot.logging import get_logger

log = get_logger(__name__)


def _git_sha() -> str:
    return os.environ.get("GIT_SHA", "").strip() or "local"


async def ingest_document(
    ctx: dict[str, Any],
    file_path: str,
    *,
    source_path: str | None = None,
) -> dict[str, Any]:
    """Ingest a single KB document into PostgreSQL + ChromaDB and notify API workers."""
    del ctx
    settings = get_settings()
    engine = create_engine(settings)
    factory = create_session_factory(engine)
    try:
        service = IngestService(
            settings,
            DbKbStore(factory),
            FastEmbedEmbedder(settings.embed_model),
            ChromaVectorIndex(settings.chroma_url),
            notifier=RedisKbNotifier(settings.redis_url),
        )
        target = Path(file_path)
        source = source_path or f"kb/{target.name}"
        result = await service.ingest_path(target, source_path=source)
        return {
            "action": result.action,
            "source_path": result.source_path,
            "version": result.version,
            "chunks": result.chunks,
            "reason": result.reason,
        }
    finally:
        await engine.dispose()


async def reindex_all(ctx: dict[str, Any]) -> dict[str, Any]:
    """Rebuild ChromaDB vectors cleanly from active PostgreSQL chunks."""
    del ctx
    settings = get_settings()
    engine = create_engine(settings)
    factory = create_session_factory(engine)
    try:
        service = IngestService(
            settings,
            DbKbStore(factory),
            FastEmbedEmbedder(settings.embed_model),
            ChromaVectorIndex(settings.chroma_url),
            notifier=RedisKbNotifier(settings.redis_url),
        )
        res = await service.reindex_all()
        return {"chunks": res.chunks, "batches": res.batches, "documents": res.documents}
    finally:
        await engine.dispose()


async def run_eval(
    ctx: dict[str, Any],
    *,
    suite: str = "deterministic",
) -> dict[str, Any]:
    """Execute evaluation suite and persist summary/case rows into `eval_runs`."""
    del ctx
    eval_run_mod = importlib.import_module("evals.run")

    settings = get_settings()
    started = datetime.now(UTC)
    report = await eval_run_mod.execute_eval(suite=suite, settings=settings)
    ended = datetime.now(UTC)

    engine = create_engine(settings)
    factory = create_session_factory(engine)
    try:
        store = DbEvalStore(factory)
        cases = [
            EvalCaseResultView(
                case_id=str(item["id"]),
                metric="pass",
                score=1.0 if item.get("passed") else 0.0,
                passed=bool(item.get("passed")),
                detail=dict(item),
            )
            for item in report.get("cases", [])
            if isinstance(item, dict)
        ]
        saved = await store.save_eval_run(
            suite=suite,
            dataset_version=str(report.get("dataset_version", "v1")),
            config_hash=str(report.get("config_hash") or config_fingerprint(settings)),
            git_sha=_git_sha(),
            status="completed",
            summary={
                "layer_b": report.get("layer_b", {}),
                "ragas": report.get("ragas", {}),
                "judge": report.get("judge", {}),
            },
            results=cases,
            started_at=started,
            ended_at=ended,
        )
        return {"eval_run_id": str(saved.id), "status": saved.status, "cases": len(cases)}
    finally:
        await engine.dispose()


async def run_retention_sweep(
    *,
    session_factory: Any,
    retention_days: int,
    now: datetime | None = None,
) -> dict[str, int]:
    """Purge expired idempotency keys and conversations/audit logs older than `retention_days`."""
    current = now or datetime.now(UTC)
    cutoff = current - timedelta(days=max(1, retention_days))
    async with session_factory() as session, session.begin():
        idem_res = await session.execute(
            delete(IdempotencyKey).where(IdempotencyKey.expires_at < current)
        )
        conv_res = await session.execute(
            delete(Conversation).where(Conversation.updated_at < cutoff)
        )
        audit_res = await session.execute(delete(AuditLog).where(AuditLog.created_at < cutoff))
        return {
            "idempotency_keys_deleted": int(getattr(idem_res, "rowcount", 0) or 0),
            "conversations_deleted": int(getattr(conv_res, "rowcount", 0) or 0),
            "audit_rows_deleted": int(getattr(audit_res, "rowcount", 0) or 0),
        }


async def retention_sweep(
    ctx: dict[str, Any], *, retention_days: int | None = None
) -> dict[str, int]:
    del ctx
    settings: Settings = get_settings()
    engine = create_engine(settings)
    factory = create_session_factory(engine)
    try:
        days = retention_days if retention_days is not None else settings.retention_days
        counts = await run_retention_sweep(session_factory=factory, retention_days=days)
        log.info("worker_retention_sweep_complete", **counts)
        return counts
    finally:
        await engine.dispose()


async def reseed_demo(ctx: dict[str, Any], *, force: bool = True) -> dict[str, str]:
    """Reset demo customer/order/escalation tables in non-production demo environments."""
    del ctx
    settings = get_settings()
    if settings.env == "prod" or not settings.demo_mode:
        raise RuntimeError("reseed_demo is forbidden when ENV=prod or DEMO_MODE=false")
    engine = create_engine(settings)
    factory = create_session_factory(engine)
    try:
        async with factory() as session, session.begin():
            if not force:
                existing = (await session.execute(select(Customer).limit(1))).scalar_one_or_none()
                if existing is not None:
                    return {"status": "skipped"}
            else:
                # Delete children before parents to respect foreign keys.
                for model in (
                    Refund,
                    Ticket,
                    Escalation,
                    Confirmation,
                    Message,
                    AgentRun,
                    Conversation,
                    OrderItem,
                    Order,
                    Customer,
                    IdempotencyKey,
                    AuditLog,
                    PolicyRule,
                ):
                    await session.execute(delete(model))
                for key, (value, description) in POLICY_RULES.items():
                    session.add(PolicyRule(key=key, value=value, description=description))
                demo_pw = os.environ.get("DEMO_ADMIN_PASSWORD", "").strip()
                if (
                    demo_pw
                    and (
                        await session.execute(
                            select(AdminUser).where(AdminUser.email == "admin@northlane.example")
                        )
                    ).scalar_one_or_none()
                    is None
                ):
                    session.add(
                        AdminUser(
                            email="admin@northlane.example",
                            password_hash=hash_password(demo_pw),
                            display_name="Demo Admin",
                            role="admin",
                        )
                    )
                for persona in PERSONAS:
                    session.add(
                        Customer(
                            email=str(persona["email"]),
                            display_name=str(persona["name"]),
                            tier=str(persona["tier"]),
                            persona_key=str(persona["key"]),
                        )
                    )
    finally:
        await engine.dispose()
    log.info("worker_reseed_complete", force=force)
    return {"status": "ok"}


async def consistency_check(ctx: dict[str, Any]) -> dict[str, Any]:
    """Verify PostgreSQL active chunk count matches ChromaDB vector count."""
    del ctx
    settings = get_settings()
    engine = create_engine(settings)
    factory = create_session_factory(engine)
    try:
        kb_store = DbKbStore(factory)
        vectors = ChromaVectorIndex(settings.chroma_url)
        pg_count = await kb_store.count_active_chunks()
        chroma_count = await vectors.count()
        consistent = pg_count == chroma_count
        if not consistent:
            log.warning(
                "kb_consistency_mismatch",
                postgres_chunks=pg_count,
                chroma_vectors=chroma_count,
            )
        return {
            "consistent": consistent,
            "postgres_chunks": pg_count,
            "chroma_vectors": chroma_count,
        }
    finally:
        await engine.dispose()
