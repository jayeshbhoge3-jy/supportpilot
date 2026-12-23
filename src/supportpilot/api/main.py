"""FastAPI application factory (composition root)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from redis.asyncio import Redis
from starlette.exceptions import HTTPException as StarletteHTTPException

from supportpilot import __version__
from supportpilot.adapters.cache import RedisCacheBackend, RedisDailyBudgetStore
from supportpilot.adapters.db.chat_store import DbChatStore, DbRunObserver
from supportpilot.adapters.db.confirmations import DbConfirmationsStore
from supportpilot.adapters.db.escalation_store import DbEscalationStore
from supportpilot.adapters.db.eval_store import DbEvalStore
from supportpilot.adapters.db.metrics_store import DbMetricsStore
from supportpilot.adapters.db.policy_repo import PolicyRepo
from supportpilot.adapters.db.session import create_engine, create_session_factory
from supportpilot.adapters.db.tool_context import build_tool_context_factory
from supportpilot.adapters.llm.factory import build_llm
from supportpilot.adapters.rate_limit import RedisRateLimiter
from supportpilot.adapters.redis_counters import RedisCacheCounters
from supportpilot.adapters.retrieval import (
    ChromaVectorIndex,
    DbKbStore,
    FastEmbedEmbedder,
    FastEmbedReranker,
    InMemoryKeywordIndex,
    RedisKbNotifier,
    listen_kb_changes,
)
from supportpilot.adapters.tracing import build_tracer
from supportpilot.api.errors import Problem, problem_response
from supportpilot.api.health import router as health_router
from supportpilot.api.middleware import RequestIDMiddleware
from supportpilot.api.routers.admin import router as admin_router
from supportpilot.api.routers.auth import router as auth_router
from supportpilot.api.routers.conversations import router as conversations_router
from supportpilot.api.routers.kb import router as kb_router
from supportpilot.api.routers.metrics import router as metrics_router
from supportpilot.app.agent import GraphDeps, build_graph
from supportpilot.app.retrieval import HybridRetrievalService, IngestService
from supportpilot.app.retrieval.ingest import keyword_documents
from supportpilot.app.services.chat_service import ChatService
from supportpilot.app.services.escalation_service import EscalationService
from supportpilot.app.services.metrics_service import MetricsService
from supportpilot.app.tools import build_registry
from supportpilot.config import Settings, get_settings
from supportpilot.domain.policy import DEFAULT_POLICY
from supportpilot.logging import configure_logging, get_logger

log = get_logger(__name__)


def _psycopg_dsn(url: str) -> str:
    return url.replace("postgresql+asyncpg://", "postgresql://").replace(
        "postgresql+psycopg://", "postgresql://"
    )


@asynccontextmanager
async def _checkpointer(settings: Settings) -> AsyncIterator[Any]:
    if settings.checkpointer == "postgres":
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        async with AsyncPostgresSaver.from_conn_string(
            _psycopg_dsn(settings.database_url)
        ) as saver:
            await saver.setup()
            yield saver
    else:
        from langgraph.checkpoint.memory import InMemorySaver

        yield InMemorySaver()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = create_engine(settings)
        session_factory = create_session_factory(engine)
        store = DbChatStore(session_factory)
        confirmations = DbConfirmationsStore(session_factory)
        escalation_store = DbEscalationStore(session_factory)
        observer = DbRunObserver(session_factory)
        redis = Redis.from_url(settings.redis_url, decode_responses=True)
        rate_limiter = RedisRateLimiter(redis)
        gateway = build_llm(settings, redis)
        tracer = build_tracer(settings)
        metrics_store = DbMetricsStore(session_factory)
        cache = RedisCacheBackend(redis)
        daily_budget = RedisDailyBudgetStore(redis)
        cache_counters = RedisCacheCounters(redis)
        tools = build_registry()
        policy = DEFAULT_POLICY

        kb_store = DbKbStore(session_factory)
        embedder = await asyncio.to_thread(FastEmbedEmbedder, settings.embed_model)
        reranker = FastEmbedReranker(settings.rerank_model)
        vector_index = ChromaVectorIndex(settings.chroma_url)
        keyword_index = InMemoryKeywordIndex()
        retrieval = HybridRetrievalService(
            settings,
            embedder,
            vector_index,
            keyword_index,
            kb_store,
            reranker=reranker,
            cache=cache,
        )

        async def reload_keyword_index() -> None:
            chunks = await kb_store.list_active_chunks()
            await keyword_index.rebuild(keyword_documents(chunks))
            await cache.invalidate_faq()

        async with _checkpointer(settings) as checkpointer:
            if settings.checkpointer == "postgres":
                async with session_factory() as session:
                    policy = await PolicyRepo(session).load()
            try:
                await reload_keyword_index()
            except Exception:
                log.exception("kb_keyword_initial_build_failed")
            graph = build_graph(
                GraphDeps(
                    settings=settings,
                    llm=gateway,
                    tools=tools,
                    observer=observer,
                    tool_context_factory=build_tool_context_factory(session_factory, observer),
                    confirmations=confirmations,
                    policy=policy,
                    retriever=retrieval,
                    tracer=tracer,
                    cache=cache,
                ),
                checkpointer=checkpointer,
            )
            listener = asyncio.create_task(listen_kb_changes(redis, reload_keyword_index))
            app.state.gateway = gateway
            app.state.redis = redis
            app.state.cache = cache
            app.state.daily_budget = daily_budget
            app.state.tracer = tracer
            app.state.chat_store = store
            app.state.kb_store = kb_store
            app.state.vector_index = vector_index
            app.state.keyword_index = keyword_index
            app.state.retrieval_service = retrieval
            app.state.reload_keyword_index = reload_keyword_index
            app.state.eval_store = DbEvalStore(session_factory)
            app.state.ingest_service = IngestService(
                settings,
                kb_store,
                embedder,
                vector_index,
                notifier=RedisKbNotifier(settings.redis_url),
            )
            app.state.chat_service = ChatService(
                settings,
                graph,
                store,
                confirmations,
                tracer=tracer,
                daily_budget=daily_budget,
            )
            app.state.escalation_service = EscalationService(escalation_store, settings)
            app.state.metrics_service = MetricsService(
                settings, metrics_store, gateway, cache_counters
            )
            app.state.rate_limiter = rate_limiter
            log.info(
                "app_started",
                env=settings.env,
                version=__version__,
                llm_mode=settings.llm_mode,
                checkpointer=settings.checkpointer,
            )
            try:
                yield
            finally:
                listener.cancel()
                with suppress(asyncio.CancelledError):
                    await listener
                await tracer.aflush()
                await tracer.aclose()
                await gateway.aclose()
                await redis.aclose()
                await engine.dispose()
                log.info("app_stopped")

    app = FastAPI(
        title="SupportPilot API",
        version=__version__,
        lifespan=lifespan,
        openapi_url="/openapi.json",
    )
    app.state.settings = settings

    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Idempotency-Key", "X-Request-ID"],
        expose_headers=["X-Request-ID", "Retry-After"],
    )

    @app.exception_handler(Problem)
    async def _problem_handler(request: Request, exc: Problem) -> JSONResponse:
        return problem_response(request, exc)

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        return problem_response(
            request,
            Problem(
                422,
                "Validation failed",
                type_slug="validation-failed",
                errors=[
                    {"location": list(err.get("loc", [])), "message": err.get("msg", "")}
                    for err in exc.errors()
                ],
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return problem_response(
            request,
            Problem(exc.status_code, str(exc.detail), type_slug="http-error"),
        )

    @app.exception_handler(Exception)
    async def _unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled_error", path=request.url.path)
        return problem_response(
            request,
            Problem(
                500,
                "Internal server error",
                type_slug="internal-error",
                detail="The request could not be completed.",
            ),
        )

    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(conversations_router)
    app.include_router(kb_router)
    app.include_router(admin_router)
    app.include_router(metrics_router)
    return app


app = create_app()
