"""List-price table for shadow cost (PRD 7.3, 11.2).

The free tiers bill $0. Shadow cost multiplies token counts by public list prices,
so the number is meaningful in an interview and comparable across models. Values
are estimates, not a billing source; update them with the snapshot in
docs/free-tier-snapshot.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal


@dataclass(frozen=True)
class ModelPrice:
    input_per_mtok: Decimal
    output_per_mtok: Decimal


USD_MICRO = Decimal("0.000001")

# Public list prices, USD per million tokens, read December 2026.
PRICES: dict[str, ModelPrice] = {
    "llama-3.1-8b-instant": ModelPrice(Decimal("0.05"), Decimal("0.08")),
    "llama-3.3-70b-versatile": ModelPrice(Decimal("0.59"), Decimal("0.79")),
    "gemini-2.0-flash": ModelPrice(Decimal("0.10"), Decimal("0.40")),
    "gemini-2.5-flash": ModelPrice(Decimal("0.30"), Decimal("2.50")),
    "meta-llama/llama-3.3-70b-instruct:free": ModelPrice(Decimal("0"), Decimal("0")),
}

# Unknown models get a conservative estimate so shadow cost never silently reads zero.
UNKNOWN_MODEL_PRICE = ModelPrice(Decimal("0.50"), Decimal("1.50"))


def price_for(model: str) -> ModelPrice:
    return PRICES.get(model, UNKNOWN_MODEL_PRICE)


def shadow_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> Decimal:
    return shadow_cost_from_price(price_for(model), prompt_tokens, completion_tokens)


def shadow_cost_from_price(
    price: ModelPrice, prompt_tokens: int, completion_tokens: int
) -> Decimal:
    cost = (
        Decimal(prompt_tokens) * price.input_per_mtok
        + Decimal(completion_tokens) * price.output_per_mtok
    ) / Decimal(1_000_000)
    return cost.quantize(USD_MICRO, rounding=ROUND_HALF_UP)
