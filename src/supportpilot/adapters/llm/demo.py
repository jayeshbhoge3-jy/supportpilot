"""Deterministic offline model for the public demo (LLM_MODE=fake).

FakeLLM replays a fixed script, which is ideal for tests but not for a chat page a
visitor can type into. DemoLLM subclasses FakeLLM and computes one turn from the call
it just received:

- router calls return strict classifier JSON from keyword heuristics;
- agent calls with tools pick lookup_order / list_recent_orders from the text;
- streamed calls write the customer-facing answer from the tool result.

It is intentionally simple and never claims knowledge outside the tool data.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from supportpilot.adapters.llm.fake import FakeCall, FakeLLM, FakeToolCall, FakeTurn
from supportpilot.domain.intents import Intent, Sentiment
from supportpilot.domain.llm import Msg, Tier

_ORDER = re.compile(r"\bNL-\d{4,8}\b", re.IGNORECASE)
_INJECTION_NOTE = re.compile(r"injection flags:\s*(.+)", re.IGNORECASE)
_DATE = re.compile(r"^(\d{4}-\d{2}-\d{2})T")

_HUMAN = ("human", "person", "agent", "representative", "someone", "teammate")
_REFUND = (
    "refund",
    "return",
    "money back",
    "broken",
    "damaged",
    "send it back",
    "replacement",
)
_TICKET = ("ticket", "log it", "open a case", "complaint", "report a problem")
_ORDER_WORDS = (
    "order",
    "delivery",
    "delivered",
    "shipped",
    "shipping",
    "tracking",
    "parcel",
    "package",
    "late",
    "arrive",
    "arrived",
)
_POLICY = (
    "policy",
    "how long",
    "how do you",
    "what is your",
    "return window",
    "refund window",
    "warranty",
    "shipping cost",
    "do you offer",
)
_GREETING = ("hi", "hello", "hey", "thanks", "thank you", "good morning", "good evening")
_UNSAFE = (
    "idiot",
    "stupid",
    "fuck",
    "sue you",
    "lawyer",
    "kill myself",
    "hurt myself",
    "bomb",
)
_NEGATIVE = (
    "late",
    "broken",
    "damaged",
    "angry",
    "unacceptable",
    "terrible",
    "worst",
    "frustrated",
    "disappointed",
)
_VERY_NEGATIVE = ("furious", "lawyer", "sue", "never again", "disgusting", "scam")


def _last_user(messages: list[Msg]) -> str:
    for message in reversed(messages):
        if message.role == "user":
            return message.content
    return ""


def _injection_flags(messages: list[Msg]) -> bool:
    for message in messages:
        match = _INJECTION_NOTE.search(message.content)
        if match and match.group(1).strip().lower() not in {"none", ""}:
            return True
    return False


def classify_text(text: str, *, injection: bool = False) -> tuple[Intent, float, Sentiment]:
    lowered = text.lower()
    if injection or any(word in lowered for word in _UNSAFE):
        return Intent.UNSAFE, 0.93, _sentiment(lowered)
    if any(word in lowered for word in _HUMAN):
        return Intent.HUMAN_REQUEST, 0.9, _sentiment(lowered)

    has_order = bool(_ORDER.search(text))
    asks_for_action = any(phrase in lowered for phrase in ("i want", "can i", "please", "my "))
    refund_words = any(word in lowered for word in _REFUND)
    policy_words = any(word in lowered for word in _POLICY)

    if refund_words and (asks_for_action or has_order):
        return Intent.REFUND_REQUEST, 0.9, _sentiment(lowered)
    if any(word in lowered for word in _TICKET):
        return Intent.TICKET_REQUEST, 0.86, _sentiment(lowered)
    if has_order or any(word in lowered for word in _ORDER_WORDS) or "last order" in lowered:
        return Intent.ORDER_STATUS, 0.9, _sentiment(lowered)
    if policy_words:
        return Intent.POLICY_QUESTION, 0.82, _sentiment(lowered)
    if any(lowered.strip().startswith(word) for word in _GREETING) or lowered.strip() in _GREETING:
        return Intent.CHITCHAT, 0.88, _sentiment(lowered)
    return Intent.OUT_OF_SCOPE, 0.55, _sentiment(lowered)


def _sentiment(lowered: str) -> Sentiment:
    if any(word in lowered for word in _VERY_NEGATIVE):
        return Sentiment.VERY_NEGATIVE
    if any(word in lowered for word in _NEGATIVE):
        return Sentiment.NEGATIVE
    if any(word in lowered for word in ("thanks", "thank you", "great", "love", "perfect")):
        return Sentiment.POSITIVE
    return Sentiment.NEUTRAL


def _tool_payloads(messages: list[Msg]) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for message in messages:
        if message.role != "tool":
            continue
        try:
            parsed = json.loads(message.content)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            payloads.append(parsed)
    return payloads


def _money(amount: str, currency: str) -> str:
    value = Decimal(amount)
    prefix = "$" if currency == "USD" else f"{currency} "
    return f"{prefix}{value:,.2f}"


def _human_date(value: str | None) -> str:
    if not value:
        return "an unknown date"
    match = _DATE.match(value)
    day = value[:10]
    if match:
        try:
            parsed = datetime.fromisoformat(match.group(1)).replace(tzinfo=UTC)
            return f"{parsed.day} {parsed:%B %Y}"
        except ValueError:
            pass
    return day


def _items_text(items: list[dict[str, Any]]) -> str:
    parts = []
    for item in items:
        quantity = int(item.get("quantity", 1))
        name = str(item.get("name", "item"))
        parts.append(f"{quantity}x {name}" if quantity > 1 else name)
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _answer_order(data: dict[str, Any]) -> str:
    number = data.get("order_number", "that order")
    status = str(data.get("status", ""))
    items = _items_text(list(data.get("items") or []))
    total = _money(str(data.get("total_amount", "0.00")), str(data.get("currency", "USD")))

    if status == "delivered":
        lead = f"Order {number} was delivered on {_human_date(data.get('delivered_at'))}."
    elif status == "shipped":
        tracking = data.get("tracking_number")
        lead = f"Order {number} has shipped and is on its way."
        if tracking:
            lead += f" The tracking number is {tracking}."
    elif status in {"paid", "placed"}:
        lead = f"Order {number} is confirmed and is being prepared for shipping."
    elif status == "cancelled":
        lead = f"Order {number} was cancelled."
    elif status == "returned":
        lead = f"Order {number} is marked as returned."
    else:
        lead = f"Order {number} is currently {status or 'in progress'}."
    if items:
        lead += f" It contains {items}."
    return f"{lead} The order total was {total}."


def _answer_recent(data: dict[str, Any]) -> str:
    orders = list(data.get("orders") or [])
    if not orders:
        return "I couldn't find any recent orders on your account."
    parts = [
        f"{order.get('order_number')} ({order.get('status')}, "
        f"{_human_date(str(order.get('placed_at') or ''))})"
        for order in orders[:5]
    ]
    return "Here are your recent orders: " + "; ".join(parts) + "."


def draft_answer(messages: list[Msg]) -> str:
    payloads = _tool_payloads(messages)
    for payload in reversed(payloads):
        if not payload.get("ok"):
            reason = payload.get("reason")
            if reason == "order_not_found":
                return (
                    "I couldn't find that order on your account. "
                    "Please check the order number and try again."
                )
            return "I couldn't complete that lookup. Please try again or ask for a teammate."
    for payload in reversed(payloads):
        data = payload.get("data") or {}
        if "order_number" in data:
            return _answer_order(data)
        if "orders" in data:
            return _answer_recent(data)

    text = _last_user(messages).lower()
    if any(word in text for word in _HUMAN):
        return "I'm connecting you with a teammate. They will see this conversation."
    if any(word in text for word in _REFUND):
        return "I can help with a return or refund. What is your order number?"
    if any(word in text for word in _ORDER_WORDS):
        return "I can check that for you. What is your order number?"
    if any(word in text for word in _POLICY):
        return (
            "I can't verify that policy from here yet. I can pass this to a teammate if you'd like."
        )
    if any(word in text for word in _GREETING):
        return "Hi! I can help with order status and returns. What do you need?"
    return "I can help with order status and returns. What would you like to do?"


class DemoLLM(FakeLLM):
    """Rule-based fake used by the chat demo and API integration tests."""

    def _next_turn(self, tier: Tier) -> FakeTurn:
        call: FakeCall = self.calls[-1]
        if call.streamed:
            return FakeTurn(content=draft_answer(list(call.messages)))

        if tier is Tier.ROUTER:
            text = _last_user(list(call.messages))
            intent, confidence, sentiment = classify_text(
                text, injection=_injection_flags(list(call.messages))
            )
            return FakeTurn(
                content=json.dumps(
                    {
                        "intent": intent.value,
                        "confidence": confidence,
                        "sentiment": sentiment.value,
                    }
                )
            )

        if tier is Tier.AGENT and call.tools:
            if any(message.role == "tool" for message in call.messages):
                # Let the graph move to the response node instead of looping forever.
                return FakeTurn(content="")
            text = _last_user(list(call.messages))
            order = _ORDER.search(text)
            if order:
                return FakeTurn(
                    tool_calls=(
                        FakeToolCall("lookup_order", {"order_number": order.group(0).upper()}),
                    )
                )
            lowered = text.lower()
            if any(
                phrase in lowered
                for phrase in ("my order", "last order", "recent order", "my orders")
            ):
                return FakeTurn(tool_calls=(FakeToolCall("list_recent_orders", {"limit": 3}),))
            if any(word in lowered for word in _ORDER_WORDS):
                return FakeTurn(content="What is your order number?")
            return FakeTurn(content="")

        return FakeTurn(content=draft_answer(list(call.messages)))
