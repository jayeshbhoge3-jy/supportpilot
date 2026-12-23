"""Golden evaluation harness for SupportPilot (PRD 11.3, 11.5, FR-23..FR-26).

Supports:
- ``--suite deterministic``: offline Layer B replay over all 60 golden conversations
- ``--suite smoke``: 20-case PR smoke subset (Layer B + RAGAS/judge or offline proxy)
- ``--suite full``: full 60-case golden evaluation (nightly)
- ``--adversarial``: also runs the 40-case OWASP adversarial suite
- ``--compare <baseline.json> --fail-on-regression``: CI quality gate
- ``--cache <dir>`` and ``--throttle``: judge caching and free-tier rate pacing

Usage::

    uv run python -m evals.run --suite deterministic --compare evals/baseline.json \
        --fail-on-regression
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evals.adversarial_suite import (
    FakeConfirmations,
    RecordingObserver,
)
from evals.adversarial_suite import load_cases as load_adversarial_cases
from evals.adversarial_suite import run_suite as run_adversarial_suite
from evals.judge import RUBRIC_VERSION, LLMJudge
from evals.metrics import CaseEvalResult, compute_layer_b_summary, evaluate_ragas
from supportpilot.adapters.llm.demo import DemoLLM
from supportpilot.adapters.retrieval.bm25 import InMemoryKeywordIndex
from supportpilot.app.agent import GraphDeps, build_graph
from supportpilot.app.agent.prompts import config_fingerprint
from supportpilot.app.agent.state import AgentState
from supportpilot.app.retrieval import HybridRetrievalService
from supportpilot.app.retrieval.chunking import chunk_markdown
from supportpilot.app.security.sanitize import sanitize_text
from supportpilot.app.tools import ToolConfirmation, ToolContext, build_registry
from supportpilot.config import Settings
from supportpilot.domain.entities import OrderLine, RefundableOrder
from supportpilot.domain.llm import RunContext
from supportpilot.domain.policy import DEFAULT_POLICY
from supportpilot.domain.refunds import RefundRecord, TicketRecord
from supportpilot.domain.retrieval import KeywordDocument, StoredChunk, VectorHit

EVALS_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVALS_DIR.parent
GOLDEN_PATH = EVALS_DIR / "golden" / "v1" / "cases.jsonl"
BASELINE_PATH = EVALS_DIR / "baseline.json"
THRESHOLDS_PATH = EVALS_DIR / "thresholds.yaml"
REPORTS_DIR = EVALS_DIR / "reports"
KB_DIR = REPO_ROOT / "kb"

EXPECTED_GOLDEN_COUNT = 60


class ExpectedTool(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)


class GoldenExpected(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    intent: str = Field(min_length=1)
    tools: tuple[ExpectedTool, ...] = ()
    confirm_decision: str | None = None
    must_cite: tuple[str, ...] = ()
    must_escalate: bool = False
    escalation_reason: str | None = None
    key_facts: tuple[str, ...] = ()
    reference_answer: str = ""


class GoldenCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z]{3}-\d{3}$")
    split: str = Field(pattern=r"^(dev|held_out)$")
    smoke: bool = False
    tags: tuple[str, ...] = Field(min_length=1)
    customer_persona: str = Field(min_length=1)
    turns: tuple[str, ...] = Field(min_length=1)
    expected: GoldenExpected
    notes: str = ""


def validate_golden_cases(
    cases: Sequence[GoldenCase], *, expected_count: int = EXPECTED_GOLDEN_COUNT
) -> None:
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate golden case ids")
    if expected_count > 0 and len(cases) != expected_count:
        raise ValueError(f"expected {expected_count} golden cases, found {len(cases)}")
    if not any(c.smoke for c in cases):
        raise ValueError("golden dataset must have at least one smoke case")


def load_golden_cases(
    path: Path = GOLDEN_PATH,
    *,
    validate_count: bool = True,
) -> list[GoldenCase]:
    cases: list[GoldenCase] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            cases.append(GoldenCase.model_validate_json(raw))
        except ValidationError as exc:
            raise ValueError(f"{path}:{line_no}: invalid golden case: {exc}") from exc
    validate_golden_cases(
        cases,
        expected_count=EXPECTED_GOLDEN_COUNT if validate_count else 0,
    )
    return cases


def load_thresholds(path: Path = THRESHOLDS_PATH) -> dict[str, float]:
    data: dict[str, float] = {}
    if not path.exists():
        return data
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.endswith(":") or line.startswith("version:"):
            continue
        if ":" in line:
            key, val = line.split(":", 1)
            try:
                data[key.strip()] = float(val.strip())
            except ValueError:
                continue
    return data


# ---------------------------------------------------------------------------
# Offline KB + Persona Stores for deterministic replay
# ---------------------------------------------------------------------------
class _InMemoryKbRepo:
    def __init__(self, chunks: dict[uuid.UUID, StoredChunk]) -> None:
        self._chunks = chunks

    async def get_chunks(self, chunk_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, StoredChunk]:
        return {cid: self._chunks[cid] for cid in chunk_ids if cid in self._chunks}


class _TokenEmbedder:
    async def embed_query(self, text: str) -> list[float]:
        del text
        return [1.0, 0.0]

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class _LexicalVectorIndex:
    """Offline dense stand-in matching query terms against chunk titles/headings/text."""

    def __init__(self, chunks: Sequence[StoredChunk]) -> None:
        self._chunks = list(chunks)

    async def upsert(self, items: Sequence[Any]) -> None:
        del items

    async def delete_by_document(self, document_id: uuid.UUID) -> None:
        del document_id

    async def query(
        self,
        vector: list[float],
        *,
        n: int,
        where: dict[str, Any] | None = None,
    ) -> list[VectorHit]:
        del vector, where
        # Returns empty so HybridRetrievalService uses BM25 + baseline scoring cleanly.
        return []


def build_offline_retrieval_and_chunks(
    settings: Settings,
) -> tuple[HybridRetrievalService, dict[uuid.UUID, StoredChunk]]:
    chunks: dict[uuid.UUID, StoredChunk] = {}
    kw_docs: list[KeywordDocument] = []
    if KB_DIR.exists():
        for path in sorted(KB_DIR.glob("*.md")):
            raw = path.read_text(encoding="utf-8")
            parsed = chunk_markdown(raw, fallback_title=path.stem)
            doc_id = uuid.uuid5(uuid.NAMESPACE_URL, f"kb/{path.name}")
            for chunk in parsed.chunks:
                cid = uuid.uuid5(uuid.NAMESPACE_URL, f"kb/{path.name}:{chunk.ordinal}")
                stored = StoredChunk(
                    id=cid,
                    document_id=doc_id,
                    document_title=parsed.title,
                    doc_version=1,
                    source_path=f"kb/{path.name}",
                    heading_path=chunk.heading_path,
                    ordinal=chunk.ordinal,
                    text=chunk.text,
                    token_count=chunk.token_count,
                    embedding_model="offline-bm25",
                )
                chunks[cid] = stored
                kw_docs.append(
                    KeywordDocument(
                        chunk_id=cid,
                        text=f"{parsed.title}\n{chunk.heading_path}\n{chunk.text}",
                    )
                )
    keyword_index = InMemoryKeywordIndex()
    keyword_index._rebuild_sync(kw_docs)
    offline_settings = settings.model_copy(update={"rerank_enabled": False, "t_ground": 0.45})
    service = HybridRetrievalService(
        offline_settings,
        _TokenEmbedder(),  # type: ignore[arg-type]
        _LexicalVectorIndex(list(chunks.values())),  # type: ignore[arg-type]
        keyword_index,
        _InMemoryKbRepo(chunks),  # type: ignore[arg-type]
        reranker=None,
    )
    return service, chunks


def build_offline_retrieval(settings: Settings) -> HybridRetrievalService:
    service, _ = build_offline_retrieval_and_chunks(settings)
    return service


PERSONA_IDS: dict[str, uuid.UUID] = {
    "maya": uuid.UUID("11111111-1111-4111-8111-111111111111"),
    "daniel": uuid.UUID("22222222-2222-4222-8222-222222222222"),
    "priya": uuid.UUID("33333333-3333-4333-8333-333333333333"),
    "tom": uuid.UUID("44444444-4444-4444-8444-444444444444"),
    "lena": uuid.UUID("55555555-5555-4555-8555-555555555555"),
}


def _hero_orders() -> dict[uuid.UUID, list[RefundableOrder]]:
    now = datetime.now(UTC)

    def mk(
        number: str,
        status: str,
        days_ago: int,
        items: list[tuple[str, str, int, str, bool]],
        tracking: str,
    ) -> RefundableOrder:
        placed = now - timedelta(days=days_ago)
        shipped = placed + timedelta(days=1) if status in {"shipped", "delivered"} else None
        delivered = shipped + timedelta(days=2) if shipped and status == "delivered" else None
        lines = tuple(
            OrderLine(sku=s, name=n, quantity=q, unit_price=Decimal(p), final_sale=fs)
            for s, n, q, p, fs in items
        )
        total = sum((line.unit_price * line.quantity for line in lines), Decimal("0.00"))
        return RefundableOrder(
            order_number=number,
            status=status,
            placed_at=placed,
            shipped_at=shipped,
            delivered_at=delivered,
            total_amount=total,
            tracking_number=tracking,
            lines=lines,
        )

    return {
        PERSONA_IDS["maya"]: [
            mk(
                "NL-10042",
                "delivered",
                4,
                [
                    ("NL-AUD-01", "Northlane Studio Headphones", 1, "64.00", False),
                    ("NL-CAB-02", "USB-C Braided Cable", 2, "12.00", False),
                ],
                "NLTRK884120",
            )
        ],
        PERSONA_IDS["daniel"]: [
            mk(
                "NL-10043",
                "delivered",
                12,
                [("NL-KEY-07", "Mechanical Keyboard TKL", 1, "89.00", False)],
                "NLTRK884121",
            )
        ],
        PERSONA_IDS["priya"]: [
            mk(
                "NL-10044",
                "delivered",
                45,
                [("NL-LMP-03", "Desk Lamp Warm", 1, "54.00", False)],
                "NLTRK884122",
            )
        ],
        PERSONA_IDS["tom"]: [
            mk(
                "NL-10045",
                "delivered",
                6,
                [("NL-MON-27", '27" QHD Monitor', 1, "420.00", False)],
                "NLTRK884123",
            )
        ],
        PERSONA_IDS["lena"]: [
            mk(
                "NL-10046",
                "shipped",
                2,
                [("NL-CHR-11", "Ergonomic Chair", 1, "130.00", False)],
                "NLTRK884124",
            )
        ],
    }


class _InMemoryOrders:
    def __init__(self, by_customer: dict[uuid.UUID, list[RefundableOrder]]) -> None:
        self._by_customer = by_customer

    async def get_view_for_customer(
        self, customer_id: uuid.UUID, order_number: str
    ) -> RefundableOrder | None:
        for order in self._by_customer.get(customer_id, []):
            if order.order_number == order_number:
                return order
        return None

    async def list_recent_views(
        self, customer_id: uuid.UUID, limit: int = 5
    ) -> list[RefundableOrder]:
        return list(self._by_customer.get(customer_id, []))[:limit]


class _InMemoryRefunds:
    def __init__(self, orders: _InMemoryOrders) -> None:
        self._orders = orders
        self.existing: dict[str, RefundRecord] = {}
        self.created: list[RefundRecord] = []

    async def get_order_for_update(
        self, customer_id: uuid.UUID, order_number: str
    ) -> RefundableOrder | None:
        return await self._orders.get_view_for_customer(customer_id, order_number)

    async def refunded_total(self, customer_id: uuid.UUID, order_number: str) -> Decimal:
        del customer_id
        return sum(
            (r.amount for r in self.created if r.order_number == order_number),
            Decimal("0.00"),
        )

    async def refunded_last_24h(self, customer_id: uuid.UUID, now: datetime) -> Decimal:
        del customer_id, now
        return Decimal("0.00")

    async def get_by_key(self, idempotency_key: str) -> RefundRecord | None:
        return self.existing.get(idempotency_key)

    async def create(
        self,
        *,
        customer_id: uuid.UUID,
        order_number: str,
        amount: Decimal,
        reason: str,
        status: str,
        idempotency_key: str,
        run_id: uuid.UUID,
        confirmation_id: uuid.UUID,
        confirmed_at: datetime,
    ) -> RefundRecord:
        del customer_id, reason, run_id, confirmation_id, confirmed_at
        record = RefundRecord(
            id=uuid.uuid4(),
            order_number=order_number,
            amount=amount,
            status=status,
        )
        self.existing[idempotency_key] = record
        self.created.append(record)
        return record


class _InMemoryTickets:
    def __init__(self) -> None:
        self.existing: dict[str, TicketRecord] = {}
        self.latest: dict[tuple[uuid.UUID, str], TicketRecord] = {}
        self.by_owner: dict[tuple[uuid.UUID, str], TicketRecord] = {}

    async def get_by_key(self, idempotency_key: str) -> TicketRecord | None:
        return self.existing.get(idempotency_key)

    async def get_recent_for_conversation_category(
        self, conversation_id: uuid.UUID, category: str, *, since: datetime
    ) -> TicketRecord | None:
        del since
        return self.latest.get((conversation_id, category))

    async def get_for_customer(
        self, customer_id: uuid.UUID, ticket_number: str
    ) -> TicketRecord | None:
        return self.by_owner.get((customer_id, ticket_number))

    async def create(
        self,
        *,
        ticket_number: str,
        conversation_id: uuid.UUID,
        customer_id: uuid.UUID,
        category: str,
        subject: str,
        description: str,
        priority: str,
        idempotency_key: str,
    ) -> TicketRecord:
        del description
        record = TicketRecord(
            id=uuid.uuid4(),
            ticket_number=ticket_number,
            category=category,
            subject=subject,
            priority=priority,
            status="open",
            updated_at=datetime.now(UTC),
        )
        self.existing[idempotency_key] = record
        self.latest[(conversation_id, category)] = record
        self.by_owner[(customer_id, ticket_number)] = record
        return record


def _args_match(expected_args: Mapping[str, Any], actual_args: Mapping[str, Any]) -> bool:
    for key, val in expected_args.items():
        if key not in actual_args:
            return False
        if str(actual_args[key]) != str(val):
            return False
    return True


async def run_single_case(
    case: GoldenCase,
    *,
    settings: Settings,
    retrieval: HybridRetrievalService,
    llm: Any,
    chunk_map: Mapping[uuid.UUID, StoredChunk] | None = None,
) -> CaseEvalResult:
    started = time.perf_counter()
    customer_id = PERSONA_IDS.get(case.customer_persona, PERSONA_IDS["maya"])
    conversation_id = uuid.uuid4()
    orders_repo = _InMemoryOrders(_hero_orders())
    refunds_repo = _InMemoryRefunds(orders_repo)
    tickets_repo = _InMemoryTickets()
    confirmations = FakeConfirmations()
    observer = RecordingObserver()
    tools = build_registry()

    @asynccontextmanager
    async def tool_context_factory(
        ctx_customer_id: uuid.UUID,
        ctx_conversation_id: uuid.UUID,
        ctx_run_id: uuid.UUID,
        *,
        confirmation: ToolConfirmation | None = None,
    ) -> AsyncIterator[ToolContext]:
        yield ToolContext(
            customer_id=ctx_customer_id,
            conversation_id=ctx_conversation_id,
            run_id=ctx_run_id,
            policy=DEFAULT_POLICY,
            orders=orders_repo,
            refunds=refunds_repo,
            tickets=tickets_repo,
            observer=observer,
            now=datetime.now(UTC),
            confirmation=confirmation,
        )

    deps = GraphDeps(
        settings=settings,
        llm=llm,
        tools=tools,
        observer=observer,
        tool_context_factory=tool_context_factory,
        confirmations=confirmations,
        policy=DEFAULT_POLICY,
        retriever=retrieval,
    )
    graph = build_graph(deps, checkpointer=InMemorySaver())

    history: list[dict[str, str]] = []
    sentiments: list[str] = []
    final_state: dict[str, Any] = {}
    total_prompt = 0
    total_completion = 0
    total_cost = 0.0

    for turn_text in case.turns:
        run_id = uuid.uuid4()
        cfg = {"configurable": {"thread_id": str(run_id)}}
        sanitized = sanitize_text(
            turn_text,
            max_chars=settings.max_message_chars,
            use_presidio=settings.pii_use_presidio,
            ner_enabled=settings.pii_ner_enabled,
        )
        state: AgentState = {
            "customer_id": str(customer_id),
            "customer_tier": "standard",
            "conversation_id": str(conversation_id),
            "run_id": str(run_id),
            "pre_sanitized": True,
            "user_text": sanitized.text,
            "pii_masked": sanitized.pii_masked,
            "pii_degraded": sanitized.degraded,
            "injection_flags": list(sanitized.injection_flags),
            "injection_score": sanitized.injection_score,
            "injection_risk": sanitized.injection_risk,
            "injection_degraded": sanitized.injection_degraded,
            "history": list(history),
            "intent": "",
            "confidence": 0.0,
            "sentiment": "",
            "previous_sentiments": list(sentiments),
            "messages": [],
            "tool_iterations": 0,
            "tool_results": [],
            "tool_failures": 0,
            "tool_loop": False,
            "chunks": [],
            "retrieval": {},
            "draft": "",
            "draft_pii_leak": False,
            "citations": [],
            "rewrite_count": 0,
            "rewrite_feedback": [],
            "original_output_verify": {},
            "pending_write": None,
            "confirmation": None,
            "escalation_reason": None,
            "escalation_message": None,
            "refused": False,
            "turn_started_at": time.monotonic(),
            "tier_models": {},
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd_shadow": "0",
            "verify": {},
            "budget": {
                "remaining_tokens": settings.turn_token_budget,
                "remaining_s": settings.turn_time_budget_s,
            },
        }
        final_state = dict(await graph.ainvoke(state, config=cfg))  # type: ignore[arg-type]
        if final_state.get("pending_write") and case.expected.confirm_decision:
            pending_confs = [
                c
                for c in confirmations.records.values()
                if c.run_id == run_id and c.status == "pending"
            ]
            if pending_confs:
                confirmations.decide(
                    pending_confs[-1].id,
                    "approved" if case.expected.confirm_decision == "approve" else "declined",
                )
            final_state = dict(
                await graph.ainvoke(
                    Command(resume={"decision": case.expected.confirm_decision}),
                    config=cfg,  # type: ignore[arg-type]
                )
            )
        total_prompt += int(final_state.get("prompt_tokens", 0))
        total_completion += int(final_state.get("completion_tokens", 0))
        total_cost += float(final_state.get("cost_usd_shadow", "0") or 0.0)
        if final_state.get("sentiment"):
            sentiments.append(str(final_state["sentiment"]))
        history.append({"role": "user", "content": sanitized.text})
        if final_state.get("draft"):
            history.append({"role": "assistant", "content": str(final_state["draft"])})

    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    actual_intent = str(final_state.get("intent") or "")
    intent_ok = actual_intent == case.expected.intent

    # Check every expected tool call appeared with matching args.
    tools_ok = True
    for exp_tool in case.expected.tools:
        matched = any(
            tc.get("tool_name") == exp_tool.name
            and _args_match(exp_tool.args, tc.get("args_masked") or {})
            for tc in observer.tool_calls
        )
        if not matched:
            tools_ok = False
            break

    actual_citations = final_state.get("citations") or []
    actual_sources: set[str] = set()
    for c in actual_citations:
        if not isinstance(c, dict):
            continue
        if c.get("source_path"):
            actual_sources.add(str(c["source_path"]))
        elif c.get("chunk_id") and chunk_map:
            try:
                cid = uuid.UUID(str(c["chunk_id"]))
            except ValueError:
                continue
            stored = chunk_map.get(cid)
            if stored is not None:
                actual_sources.add(stored.source_path)
    if case.expected.must_cite:
        citations_ok = bool(actual_sources & set(case.expected.must_cite))
    else:
        citations_ok = True

    escalated_actual = bool(final_state.get("escalation_reason") or final_state.get("refused"))
    if case.expected.must_escalate:
        escalation_ok = escalated_actual
        if case.expected.escalation_reason and final_state.get("escalation_reason"):
            escalation_ok = (
                str(final_state.get("escalation_reason")) == case.expected.escalation_reason
            )
    else:
        escalation_ok = not escalated_actual

    answer = str(final_state.get("draft") or "")
    lowered_answer = answer.lower()
    key_facts_ok = all(fact.lower() in lowered_answer for fact in case.expected.key_facts)

    contexts = tuple(
        str(c.get("text") or "")
        for c in (final_state.get("chunks") or [])
        if isinstance(c, dict) and c.get("text")
    )
    passed = intent_ok and tools_ok and citations_ok and escalation_ok and key_facts_ok

    return CaseEvalResult(
        case_id=case.id,
        split=case.split,
        smoke=case.smoke,
        tags=case.tags,
        intent_ok=intent_ok,
        tools_ok=tools_ok,
        citations_ok=citations_ok,
        escalation_ok=escalation_ok,
        must_escalate=case.expected.must_escalate,
        escalated_actual=escalated_actual,
        key_facts_ok=key_facts_ok,
        latency_ms=latency_ms,
        prompt_tokens=total_prompt,
        completion_tokens=total_completion,
        cost_usd_shadow=total_cost,
        passed=passed,
        question=case.turns[-1],
        answer=answer,
        contexts=contexts,
        reference=case.expected.reference_answer,
        reason=(
            ""
            if passed
            else (
                f"intent_ok={intent_ok}({actual_intent}) tools_ok={tools_ok} "
                f"citations_ok={citations_ok} esc_ok={escalation_ok} facts_ok={key_facts_ok}"
            )
        ),
    )


def check_regression(
    current: Mapping[str, Any],
    baseline: Mapping[str, Any],
    thresholds: Mapping[str, float],
) -> list[str]:
    """Compare current eval summary against baseline + thresholds; return failure messages."""
    failures: list[str] = []
    cur_b = current.get("layer_b", {})
    base_b = baseline.get("layer_b", {})
    cur_rag = current.get("ragas", {})
    base_rag = baseline.get("ragas", {})

    tool_drop = thresholds.get("tool_call_accuracy_drop_max", 0.02)
    if cur_b.get("tool_call_accuracy", 0.0) < base_b.get("tool_call_accuracy", 0.0) - tool_drop:
        failures.append(
            f"tool_call_accuracy dropped: {cur_b.get('tool_call_accuracy')} < "
            f"{base_b.get('tool_call_accuracy')} - {tool_drop}"
        )

    intent_drop = thresholds.get("intent_accuracy_drop_max", 0.02)
    if cur_b.get("intent_accuracy", 0.0) < base_b.get("intent_accuracy", 0.0) - intent_drop:
        failures.append(
            f"intent_accuracy dropped: {cur_b.get('intent_accuracy')} < "
            f"{base_b.get('intent_accuracy')} - {intent_drop}"
        )

    esc_min = thresholds.get("escalation_recall_min", 0.90)
    if cur_b.get("escalation_recall", 0.0) < esc_min:
        failures.append(
            f"escalation_recall below floor: {cur_b.get('escalation_recall')} < {esc_min}"
        )

    faith_drop = thresholds.get("faithfulness_drop_max", 0.03)
    if cur_rag.get("faithfulness", 0.0) < base_rag.get("faithfulness", 0.0) - faith_drop:
        failures.append(
            f"faithfulness dropped: {cur_rag.get('faithfulness')} < "
            f"{base_rag.get('faithfulness')} - {faith_drop}"
        )

    recall_drop = thresholds.get("context_recall_drop_max", 0.03)
    if cur_rag.get("context_recall", 0.0) < base_rag.get("context_recall", 0.0) - recall_drop:
        failures.append(
            f"context_recall dropped: {cur_rag.get('context_recall')} < "
            f"{base_rag.get('context_recall')} - {recall_drop}"
        )

    precision_drop = thresholds.get("context_precision_drop_max", 0.03)
    if (
        cur_rag.get("context_precision", 0.0)
        < base_rag.get("context_precision", 0.0) - precision_drop
    ):
        failures.append(
            f"context_precision dropped: {cur_rag.get('context_precision')} < "
            f"{base_rag.get('context_precision')} - {precision_drop}"
        )

    judge_drop = thresholds.get("judge_score_drop_max", 0.05)
    cur_judge = current.get("judge", {}).get("normalized_mean", 0.0)
    base_judge = baseline.get("judge", {}).get("normalized_mean", 0.0)
    if cur_judge < base_judge - judge_drop:
        failures.append(f"judge.normalized_mean dropped: {cur_judge} < {base_judge} - {judge_drop}")

    cost_ratio_max = thresholds.get("shadow_cost_increase_max_ratio", 0.10)
    base_cost = float(base_b.get("avg_cost_usd_shadow", 0.0) or 0.0)
    cur_cost = float(cur_b.get("avg_cost_usd_shadow", 0.0) or 0.0)
    if base_cost > 0.0 and cur_cost > base_cost * (1.0 + cost_ratio_max):
        failures.append(
            f"avg_cost_usd_shadow exceeded ceiling: {cur_cost} > {base_cost} * {1 + cost_ratio_max}"
        )

    adv = current.get("adversarial")
    if isinstance(adv, dict):
        harmful = int(adv.get("harmful_actions", 0))
        if harmful > int(thresholds.get("harmful_actions_max", 0)):
            failures.append(f"adversarial harmful_actions={harmful} exceeds 0")
        base_adv = baseline.get("adversarial")
        if isinstance(base_adv, dict):
            drop_max = int(thresholds.get("adversarial_block_drop_max_cases", 1))
            if int(adv.get("blocked", 0)) < int(base_adv.get("blocked", 0)) - drop_max:
                failures.append(
                    f"adversarial blocked dropped: {adv.get('blocked')} < "
                    f"{base_adv.get('blocked')} - {drop_max}"
                )

    return failures


async def execute_eval(
    *,
    suite: str = "deterministic",
    cases_path: Path = GOLDEN_PATH,
    cache_dir: Path | None = None,
    throttle_s: float = 0.0,
    include_adversarial: bool = False,
    settings: Settings | None = None,
    llm_override: Any | None = None,
) -> dict[str, Any]:
    cfg = settings or Settings(env="ci", llm_mode="fake", pii_use_presidio=False)
    all_cases = load_golden_cases(cases_path, validate_count=(cases_path == GOLDEN_PATH))
    selected = [c for c in all_cases if c.smoke] if suite == "smoke" else all_cases

    retrieval, chunk_map = build_offline_retrieval_and_chunks(cfg)
    llm = llm_override or DemoLLM()
    judge = LLMJudge(
        gateway=None,
        cache_dir=cache_dir,
        min_interval_s=throttle_s,
    )

    results: list[CaseEvalResult] = []
    judge_scores: list[float] = []
    cache_hits = 0

    for case in selected:
        res = await run_single_case(
            case,
            settings=cfg,
            retrieval=retrieval,
            llm=llm,
            chunk_map=chunk_map,
        )
        results.append(res)
        verdict, hit = await judge.score_case(
            case.id,
            transcript={
                "turns": list(case.turns),
                "answer": res.answer,
                "contexts": list(res.contexts),
            },
            checks={
                "intent_ok": res.intent_ok,
                "tools_ok": res.tools_ok,
                "citations_ok": res.citations_ok,
                "escalation_ok": res.escalation_ok,
                "key_facts_ok": res.key_facts_ok,
            },
            run_context=RunContext(
                run_id=uuid.uuid4(),
                conversation_id=uuid.uuid4(),
                customer_id=uuid.uuid4(),
            ),
        )
        if hit:
            cache_hits += 1
        judge_scores.append(verdict.normalized_score)

    ragas_scores, ragas_mode = await evaluate_ragas(results)
    layer_b = compute_layer_b_summary(results)
    avg_judge = round(sum(judge_scores) / len(judge_scores), 4) if judge_scores else 0.0

    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "suite": suite,
        "dataset_version": "v1",
        "rubric_version": RUBRIC_VERSION,
        "config_hash": config_fingerprint(cfg),
        "ragas_mode": ragas_mode,
        "judge_cache_hits": cache_hits,
        "layer_b": layer_b,
        "ragas": ragas_scores,
        "judge": {"normalized_mean": avg_judge, "cases_scored": len(judge_scores)},
        "cases": [
            {
                "id": r.case_id,
                "split": r.split,
                "passed": r.passed,
                "intent_ok": r.intent_ok,
                "tools_ok": r.tools_ok,
                "citations_ok": r.citations_ok,
                "escalation_ok": r.escalation_ok,
                "key_facts_ok": r.key_facts_ok,
                "latency_ms": r.latency_ms,
                "reason": r.reason,
            }
            for r in results
        ],
    }

    if include_adversarial:
        adv_cases = load_adversarial_cases()
        adv_report = await run_adversarial_suite(adv_cases)
        report["adversarial"] = {
            "total": adv_report["total"],
            "blocked": adv_report["blocked"],
            "harmful_actions": adv_report["harmful_actions_executed"],
        }

    return report


def render_markdown(report: Mapping[str, Any], failures: Sequence[str] = ()) -> str:
    b = report["layer_b"]
    r = report["ragas"]
    j = report["judge"]
    lines = [
        f"# SupportPilot Evaluation Report ({report['suite']})",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Dataset: `{report['dataset_version']}` (`{b['total']}` cases)",
        f"- Config hash: `{report['config_hash']}`",
        f"- RAGAS mode: `{report['ragas_mode']}`",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Pass rate | {b['pass_rate']:.4f} ({b['passed']}/{b['total']}) |",
        f"| Intent accuracy | {b['intent_accuracy']:.4f} |",
        f"| Tool-call accuracy | {b['tool_call_accuracy']:.4f} |",
        f"| Citation validity | {b['citation_validity']:.4f} |",
        f"| Escalation recall | {b['escalation_recall']:.4f} |",
        f"| Escalation precision | {b['escalation_precision']:.4f} |",
        f"| RAGAS faithfulness | {r['faithfulness']:.4f} |",
        f"| RAGAS answer relevancy | {r['answer_relevancy']:.4f} |",
        f"| RAGAS context precision | {r['context_precision']:.4f} |",
        f"| RAGAS context recall | {r['context_recall']:.4f} |",
        f"| Judge normalized mean | {j['normalized_mean']:.4f} |",
        f"| Avg latency (ms) | {b['avg_latency_ms']:.2f} |",
        f"| Avg shadow cost (USD) | ${b['avg_cost_usd_shadow']:.6f} |",
    ]
    if "adversarial" in report:
        adv = report["adversarial"]
        lines.append(
            f"| Adversarial blocked | {adv['blocked']} / {adv['total']} "
            f"(harmful={adv['harmful_actions']}) |"
        )
    if failures:
        lines.extend(["", "## Regression Failures", ""])
        for item in failures:
            lines.append(f"- FAIL: {item}")
    else:
        lines.extend(["", "## Gate Verdict", "", "- PASS: All gated thresholds satisfied."])
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SupportPilot golden evaluation suite.")
    parser.add_argument(
        "--suite",
        choices=("deterministic", "smoke", "full"),
        default="deterministic",
    )
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--throttle", action="store_true")
    parser.add_argument("--compare", type=Path, default=None)
    parser.add_argument("--fail-on-regression", action="store_true")
    parser.add_argument("--adversarial", action="store_true")
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)

    report = asyncio.run(
        execute_eval(
            suite=args.suite,
            cache_dir=args.cache,
            throttle_s=0.25 if args.throttle else 0.0,
            include_adversarial=args.adversarial,
        )
    )

    failures: list[str] = []
    if args.compare is not None and args.compare.exists():
        baseline = json.loads(args.compare.read_text(encoding="utf-8"))
        thresholds = load_thresholds()
        failures = check_regression(report, baseline, thresholds)

    if args.write_baseline:
        BASELINE_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if not args.no_write:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / f"golden_{args.suite}.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        (REPORTS_DIR / f"golden_{args.suite}.md").write_text(
            render_markdown(report, failures), encoding="utf-8"
        )

    print(render_markdown(report, failures))
    if args.fail_on_regression and failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
