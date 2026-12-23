"""Demo login and persona picker (PRD 9.2, 7.5)."""

from __future__ import annotations

from fastapi import APIRouter, Request

from supportpilot.api.deps import RateLimiterDep, SettingsDep, StoreDep, enforce_rate_limit
from supportpilot.api.errors import Problem
from supportpilot.api.schemas import (
    CustomerOut,
    DemoLoginOut,
    DemoLoginRequest,
    PersonaOut,
)
from supportpilot.app.auth import issue_customer_token
from supportpilot.app.personas import PERSONAS
from supportpilot.domain.chat import CustomerSummary

router = APIRouter(tags=["auth"])


def _customer(customer: CustomerSummary) -> CustomerOut:
    return CustomerOut(
        id=customer.id,
        display_name=customer.display_name,
        tier=customer.tier,
        persona_id=customer.persona_key,
    )


@router.post("/v1/auth/demo-login", response_model=DemoLoginOut)
async def demo_login(
    body: DemoLoginRequest,
    request: Request,
    settings: SettingsDep,
    limiter: RateLimiterDep,
    store: StoreDep,
) -> DemoLoginOut:
    client_ip = request.client.host if request.client is not None else "unknown"
    await enforce_rate_limit(limiter, f"ip:{client_ip}", limit=settings.rate_limit_ip_per_min)
    if not settings.demo_mode:
        raise Problem(404, "Not found", type_slug="demo-disabled")
    customer = await store.get_persona(body.persona_id)
    if customer is None:
        raise Problem(404, "Not found", type_slug="persona-not-found")
    token, expires_at = issue_customer_token(settings, customer.id)
    return DemoLoginOut(
        access_token=token,
        expires_at=expires_at,
        customer=_customer(customer),
    )


@router.get("/v1/personas", response_model=list[PersonaOut])
async def list_personas(store: StoreDep) -> list[PersonaOut]:
    customers = {customer.persona_key: customer for customer in await store.list_personas()}
    personas: list[PersonaOut] = []
    for metadata in PERSONAS:
        key = str(metadata["key"])
        customer = customers.get(key)
        if customer is None:
            continue
        personas.append(
            PersonaOut(
                persona_id=key,
                display_name=customer.display_name,
                tier=customer.tier,
                blurb=str(metadata.get("blurb", "")),
                example_prompts=[str(prompt) for prompt in metadata.get("example_prompts", [])],
            )
        )
    return personas
