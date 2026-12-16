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
_TICKET_NUMBER = re.compile(r"\bSP-[A-Z0-9]{6,12}\b", re.IGNORECASE)
_INJECTION_NOTE = re.compile(r"injection flags:\s*(.+)", re.IGNORECASE)
_DATE = re.compile(r"^(\d{4}-\d{2}-\d{2})T")
_EVIDENCE_HEADER = re.compile(
    r"^\[(\d+)\]\s+title:\s*(.*?)\s+\|\s+section:\s*(.*?)\s+\|\s+chunk_id:\s*(\S+)\s*$"
)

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
    "how many days",
    "how do you",
    "what is your",
    "return window",
    "refund window",
    "warranty",
    "shipping cost",
    "how much is shipping",
    "do you offer",
    "return",
    "returns",
    "refund",
    "gift card",
    "final sale",
    "sale item",
    "exchange",
    "cancel",
    "shipping",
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
    explicit_action = any(phrase in lowered for phrase in ("i want", "i need", "please", "my "))
    asks_for_action = explicit_action or "can i" in lowered
    refund_words = any(word in lowered for word in _REFUND)
    policy_words = any(word in lowered for word in _POLICY)

    if any(word in lowered for word in _TICKET):
        return Intent.TICKET_REQUEST, 0.86, _sentiment(lowered)
    if (
        refund_words
        and (asks_for_action or has_order)
        and not (policy_words and not has_order and not explicit_action)
    ):
        return Intent.REFUND_REQUEST, 0.9, _sentiment(lowered)
    if not has_order and policy_words:
        return Intent.POLICY_QUESTION, 0.82, _sentiment(lowered)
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


def _evidence_blocks(messages: list[Msg]) -> list[tuple[int, str, str, str]]:
    blocks: list[tuple[int, str, str, str]] = []
    for message in messages:
        if message.role != "system" or "EVIDENCE" not in message.content:
            continue
        lines = message.content.splitlines()
        index = 0
        while index < len(lines):
            match = _EVIDENCE_HEADER.match(lines[index].strip())
            if not match:
                index += 1
                continue
            number = int(match.group(1))
            title = match.group(2).strip()
            heading = match.group(3).strip()
            index += 1
            body: list[str] = []
            while index < len(lines) and lines[index].strip() != f"[/{number}]":
                body.append(lines[index])
                index += 1
            blocks.append((number, title, heading, "\n".join(body).strip()))
            index += 1
    return blocks


def _grounded_answer(messages: list[Msg]) -> str | None:
    for number, title, heading, body in _evidence_blocks(messages):
        snippet = " ".join(body.split())
        if not snippet:
            continue
        if len(snippet) > 360:
            snippet = snippet[:360].rsplit(" ", 1)[0].rstrip(" ,.;:") + "..."
        section = heading.split(" > ")[-1].strip() if heading else title
        return f"According to {title} ({section}): {snippet} [{number}]"
    return None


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
            parsed["tool"] = message.name
            payloads.append(parsed)
    return payloads


_MONEY = re.compile(r"\$\s*(\d+(?:\.\d{1,2})?)")


def _requested_amount(text: str) -> str | None:
    match = _MONEY.search(text)
    return match.group(1) if match else None


def _refund_reason(text: str) -> str:
    lowered = text.lower()
    if any(word in lowered for word in ("broken", "damaged", "defective")):
        return "Item arrived damaged"
    return "Customer request"


def _ticket_category(text: str) -> str:
    lowered = text.lower()
    if any(word in lowered for word in ("broken", "damaged", "defective")):
        return "damaged"
    if "missing" in lowered:
        return "missing"
    if any(word in lowered for word in ("late", "delayed", "not arrived")):
        return "late"
    if any(word in lowered for word in ("billing", "charge", "invoice", "refund")):
        return "billing"
    return "other"


def _ticket_priority(text: str) -> str:
    lowered = text.lower()
    if any(word in lowered for word in ("broken", "damaged", "missing", "urgent")):
        return "high"
    if any(word in lowered for word in ("late", "delayed")):
        return "high"
    return "normal"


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


def _answer_eligibility(data: dict[str, Any]) -> str:
    number = data.get("order_number", "that order")
    currency = str(data.get("currency", "USD"))
    max_amount = _money(str(data.get("max_amount", "0.00")), currency)
    if data.get("eligible"):
        return f"Order {number} is eligible for a refund of up to {max_amount}."
    reason = data.get("reason_code")
    if reason == "outside_window":
        return (
            f"Order {number} was delivered outside the 30-day return window, "
            "so I can't refund it automatically."
        )
    if reason == "order_not_delivered":
        return f"Order {number} hasn't been delivered yet, so I can't refund it automatically."
    if reason == "already_refunded":
        return f"Order {number} has already been refunded."
    if reason == "amount_exceeds_remaining":
        return f"The most I can refund for order {number} is {max_amount}."
    if reason in {"daily_cap", "over_human_limit"}:
        return "This refund needs a teammate to approve."
    if reason == "invalid_amount":
        return f"Tell me how much you'd like refunded, up to {max_amount}."
    return f"Order {number} isn't eligible for an automatic refund."


def _answer_refund(data: dict[str, Any]) -> str:
    number = data.get("order_number", "your order")
    currency = data.get("currency", "USD")
    amount = _money(str(data.get("amount", "0.00")), str(currency))
    if data.get("status") == "pending_approval":
        return (
            f"Your refund of {amount} for {number} needs a teammate to approve. "
            "I've sent them the details."
        )
    if data.get("status") == "approved":
        return (
            f"Done. Your refund of {amount} for {number} has been approved. "
            "It should appear in 5 to 10 business days."
        )
    return f"Your refund of {amount} for {number} is {data.get('status')}."


def _answer_ticket(data: dict[str, Any]) -> str:
    number = data.get("ticket_number", "your ticket")
    status = str(data.get("status", "open")).replace("_", " ")
    priority = data.get("priority", "normal")
    return (
        f"I've created ticket {number} for you. It is {priority} priority and currently "
        f"{status}; the support team will follow up."
    )


def _answer_ticket_status(data: dict[str, Any]) -> str:
    number = data.get("ticket_number", "that ticket")
    status = str(data.get("status", "open")).replace("_", " ")
    priority = data.get("priority", "normal")
    return (
        f"Ticket {number} is {priority} priority and currently {status}. "
        f"Last updated {_human_date(str(data.get('updated_at') or ''))}."
    )


def _reason_answer(reason: str | None, data: dict[str, Any]) -> str | None:
    currency = str(data.get("currency", "USD"))
    max_amount = _money(str(data.get("max_amount", "0.00")), currency)
    if reason == "confirmation_missing":
        return "Please confirm the request first."
    if reason == "outside_window":
        return (
            "That order is outside the 30-day return window, so I can't refund it "
            "automatically. I can pass this to a teammate."
        )
    if reason == "order_not_delivered":
        return (
            "That order hasn't been delivered yet, so I can't refund it automatically. "
            "I can pass this to a teammate."
        )
    if reason == "already_refunded":
        return "That order has already been refunded."
    if reason == "amount_exceeds_remaining":
        return f"The most I can refund for that order is {max_amount}."
    if reason in {"daily_cap", "over_human_limit"}:
        return "This refund needs a teammate to approve. I have sent them the details."
    if reason == "ticket_not_found":
        return "I couldn't find that ticket on your account."
    if reason in {"tool_error", "tool_unavailable", "invalid_arguments"}:
        return "I couldn't complete that. Please try again or ask for a teammate."
    return None


def draft_answer(messages: list[Msg]) -> str:
    payloads = _tool_payloads(messages)
    for payload in reversed(payloads):
        reason = payload.get("reason")
        data = payload.get("data") or {}
        if not payload.get("ok"):
            if reason == "order_not_found":
                return (
                    "I couldn't find that order on your account. "
                    "Please check the order number and try again."
                )
            answer = _reason_answer(reason, data)
            if answer is not None:
                return answer
            continue
        tool = payload.get("tool")
        if tool == "request_refund":
            return _answer_refund(data)
        if tool == "check_refund_eligibility":
            return _answer_eligibility(data)
        if tool == "create_ticket":
            return _answer_ticket(data)
        if tool == "get_ticket":
            return _answer_ticket_status(data)
        if "order_number" in data:
            return _answer_order(data)
        if "orders" in data:
            return _answer_recent(data)

    grounded = _grounded_answer(messages)
    if grounded is not None:
        return grounded

    text = _last_user(messages).lower()
    if any(word in text for word in _HUMAN):
        return "I'm connecting you with a teammate. They will see this conversation."
    if any(word in text for word in _REFUND):
        return "I can help with a return or refund. What is your order number?"
    if any(word in text for word in _ORDER_WORDS):
        return "I can check that for you. What is your order number?"
    if any(word in text for word in _POLICY):
        return (
            "I couldn't find a policy that answers that. "
            "I can connect you with a teammate if you'd like."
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
            text = _last_user(list(call.messages))
            lowered = text.lower()
            if any(message.role == "tool" for message in call.messages):
                payloads = _tool_payloads(list(call.messages))
                last = payloads[-1] if payloads else {}
                data = last.get("data") or {}
                if (
                    last.get("tool") == "check_refund_eligibility"
                    and last.get("ok")
                    and data.get("eligible")
                    and not data.get("needs_human")
                ):
                    amount = _requested_amount(text) or str(data.get("max_amount"))
                    return FakeTurn(
                        tool_calls=(
                            FakeToolCall(
                                "request_refund",
                                {
                                    "order_number": data.get("order_number"),
                                    "amount": amount,
                                    "reason": _refund_reason(text),
                                },
                            ),
                        )
                    )
                # A read result is enough: let the graph move to the response node.
                return FakeTurn(content="")

            ticket = _TICKET_NUMBER.search(text)
            if ticket:
                return FakeTurn(
                    tool_calls=(
                        FakeToolCall(
                            "get_ticket",
                            {"ticket_number": ticket.group(0).upper()},
                        ),
                    )
                )
            order = _ORDER.search(text)
            wants_ticket = any(word in lowered for word in _TICKET)
            if wants_ticket:
                number = order.group(0).upper() if order else "no order number"
                subject = f"Support request for {number}" if order else "Support request"
                return FakeTurn(
                    tool_calls=(
                        FakeToolCall(
                            "create_ticket",
                            {
                                "category": _ticket_category(text),
                                "subject": subject,
                                "description": f"Customer said: {text}",
                                "priority": _ticket_priority(text),
                            },
                        ),
                    )
                )
            if order:
                number = order.group(0).upper()
                if any(word in lowered for word in _REFUND):
                    args: dict[str, Any] = {
                        "order_number": number,
                        "reason": _refund_reason(text),
                    }
                    if requested := _requested_amount(text):
                        args["amount"] = requested
                    return FakeTurn(tool_calls=(FakeToolCall("check_refund_eligibility", args),))
                return FakeTurn(
                    tool_calls=(FakeToolCall("lookup_order", {"order_number": number}),)
                )
            if any(word in lowered for word in _REFUND):
                return FakeTurn(content="What is your order number?")
            if any(
                phrase in lowered
                for phrase in ("my order", "last order", "recent order", "my orders")
            ):
                return FakeTurn(tool_calls=(FakeToolCall("list_recent_orders", {"limit": 3}),))
            if any(word in lowered for word in _ORDER_WORDS):
                return FakeTurn(content="What is your order number?")
            return FakeTurn(content="")

        return FakeTurn(content=draft_answer(list(call.messages)))
