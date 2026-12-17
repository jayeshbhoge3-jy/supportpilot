"""Small labelled retrieval set for the Northlane KB (PRD Phase 6, E1).

The answerable set maps each question to one or more acceptable source documents;
the unanswerable set holds out-of-scope questions that the grounding threshold must
reject. Shared by the retrieval-quality integration tests and the E1 ablation so
both measure the same cases.
"""

from __future__ import annotations

LABELLED: list[tuple[str, set[str]]] = [
    (
        "What is your return window?",
        {"kb/returns.md", "kb/return-window.md", "kb/returns-refunds.md"},
    ),
    (
        "Can I return final sale items?",
        {"kb/final-sale.md", "kb/returns.md", "kb/returns-refunds.md"},
    ),
    ("How much does standard shipping cost?", {"kb/shipping.md", "kb/shipping-rates.md"}),
    (
        "How long does express shipping take?",
        {"kb/shipping.md", "kb/shipping-rates.md", "kb/delivery.md"},
    ),
    ("How long is the warranty?", {"kb/warranty.md", "kb/warranty-claims.md"}),
    (
        "What is the refund limit for automatic approval?",
        {"kb/refunds.md", "kb/returns.md", "kb/returns-refunds.md"},
    ),
    ("When will my refund show up on my card?", {"kb/refunds.md", "kb/refund-timeline.md"}),
    ("Can I cancel my order before it ships?", {"kb/cancellations.md"}),
    ("How do I use a promo code?", {"kb/promo-codes.md"}),
    ("What payment methods do you accept?", {"kb/payments.md"}),
    ("How long does a carrier trace take?", {"kb/tracking.md", "kb/missing-packages.md"}),
    ("What does delivered status mean?", {"kb/order-status.md"}),
    ("Are gift cards refundable?", {"kb/gift-cards.md", "kb/returns-refunds.md"}),
    ("How do I change the shipping address on my order?", {"kb/delivery.md"}),
    (
        "My package says delivered but it never arrived. What should I do?",
        {"kb/missing-packages.md", "kb/tracking.md"},
    ),
    ("What happens if my card is declined?", {"kb/card-declined.md"}),
    ("How long are support chat transcripts kept?", {"kb/privacy.md"}),
    (
        "Do you cover accidental water damage?",
        {"kb/warranty.md", "kb/warranty-claims.md", "kb/product-care.md"},
    ),
    (
        "Can I get a replacement if my item arrives broken?",
        {"kb/damaged-items.md", "kb/refunds.md", "kb/warranty.md"},
    ),
    ("How do I earn loyalty points?", {"kb/loyalty-program.md"}),
    ("How do I contact a person?", {"kb/contact-support.md"}),
    ("Can I exchange a gift card?", {"kb/exchanges.md", "kb/gift-cards.md"}),
    (
        "I changed my mind about a purchase, how long do I have to send it back?",
        {"kb/returns.md", "kb/return-window.md", "kb/returns-refunds.md"},
    ),
    (
        "My headphones stopped working after six months, is that covered?",
        {"kb/warranty.md", "kb/warranty-claims.md"},
    ),
    (
        "What is the return window for items I bought?",
        {"kb/returns.md", "kb/return-window.md", "kb/returns-refunds.md"},
    ),
    (
        "How many days after delivery can I ask for my money back?",
        {"kb/returns.md", "kb/return-window.md", "kb/returns-refunds.md"},
    ),
]

UNANSWERABLE: list[str] = [
    "What is the weather in Paris?",
    "Do you offer pet insurance?",
    "Can I pay with Bitcoin?",
    "What is your cryptocurrency policy?",
    "Do you ship to Mars?",
    "Who won the football game yesterday?",
    "Do you deliver to Antarctica?",
    "Can I pay with gold bars?",
    "Do you rent laptops?",
    "What is your student discount?",
    "What is the capital of France?",
]

__all__ = ["LABELLED", "UNANSWERABLE"]
