"""Health and readiness endpoints (PRD FR-30)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from supportpilot.adapters.health import check_dependencies, summarise
from supportpilot.config import Settings

router = APIRouter(tags=["health"])


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings  # type: ignore[no-any-return]


SettingsDep = Annotated[Settings, Depends(get_settings_dep)]


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(request: Request, settings: SettingsDep) -> JSONResponse:
    results = await check_dependencies(settings)
    dependencies_ok, detail = summarise(results)
    gateway = getattr(request.app.state, "gateway", None)
    providers: dict[str, str] = await gateway.provider_status() if gateway is not None else {}
    providers_ok = not providers or any(
        state in {"closed", "half_open", "ok"} for state in providers.values()
    )
    ok = dependencies_ok and providers_ok
    body = {
        "status": "ok" if ok else "degraded",
        "dependencies": detail,
        "providers": providers,
    }
    return JSONResponse(status_code=200 if ok else 503, content=body)
