"""Intent and sentiment taxonomy shared by the classifier, routing and persistence.

The enum values are the PRD's closed sets (6.1) and are also written to
`agent_runs.intent` / `agent_runs.sentiment`.
"""

from __future__ import annotations

from enum import StrEnum


class Intent(StrEnum):
    ORDER_STATUS = "order_status"
    REFUND_REQUEST = "refund_request"
    TICKET_REQUEST = "ticket_request"
    POLICY_QUESTION = "policy_question"
    CHITCHAT = "chitchat"
    HUMAN_REQUEST = "human_request"
    OUT_OF_SCOPE = "out_of_scope"
    UNSAFE = "unsafe"


class Sentiment(StrEnum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"
    VERY_NEGATIVE = "very_negative"


ACTION_INTENTS = frozenset({Intent.ORDER_STATUS, Intent.REFUND_REQUEST, Intent.TICKET_REQUEST})
