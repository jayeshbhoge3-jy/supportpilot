"""Demo persona metadata shared by the seed command and the public API.

The database owns identity and orders; this module only owns demo copy (blurbs and
suggested prompts). Keeping it framework-free lets both the CLI and API import it.
"""

from __future__ import annotations

from typing import Any, Final

PERSONAS: Final[list[dict[str, Any]]] = [
    {
        "key": "maya",
        "name": "Maya Chen",
        "email": "maya@example.com",
        "tier": "plus",
        "blurb": "Recent delivered order, clean refund path",
        "example_prompts": [
            "Where is my order NL-10042?",
            "Hi! What can you help me with?",
        ],
    },
    {
        "key": "daniel",
        "name": "Daniel Okafor",
        "email": "daniel@example.com",
        "tier": "standard",
        "blurb": "Delivered 12 days ago, refund eligible",
        "example_prompts": [
            "Where is NL-10043?",
            "Can I return my keyboard, NL-10043?",
        ],
    },
    {
        "key": "priya",
        "name": "Priya Nair",
        "email": "priya@example.com",
        "tier": "standard",
        "blurb": "Delivered 45 days ago, outside the refund window",
        "example_prompts": [
            "Where is NL-10044?",
            "I want a refund for NL-10044.",
        ],
    },
    {
        "key": "tom",
        "name": "Tom Alvarez",
        "email": "tom@example.com",
        "tier": "plus",
        "blurb": "High-value order that needs human approval",
        "example_prompts": [
            "Where is NL-10045?",
            "My monitor NL-10045 arrived damaged.",
        ],
    },
    {
        "key": "lena",
        "name": "Lena Fischer",
        "email": "lena@example.com",
        "tier": "standard",
        "blurb": "Delayed shipment, unhappy customer",
        "example_prompts": [
            "My chair NL-10046 is late. Where is it?",
            "I want to talk to a person.",
        ],
    },
]

PERSONA_BY_KEY: Final[dict[str, dict[str, Any]]] = {str(p["key"]): p for p in PERSONAS}
