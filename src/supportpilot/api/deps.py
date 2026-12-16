"""Shared FastAPI dependencies."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from supportpilot.api.errors import Problem
from supportpilot.app.auth import AuthError, Principal, decode_customer_token
from supportpilot.app.services.chat_service import ChatService
from supportpilot.config import Settings
from supportpilot.ports.chat import ChatStore
from supportpilot.ports.retrieval import KbStore


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings  # type: ignore[no-any-return]


def get_store(request: Request) -> ChatStore:
    return request.app.state.chat_store  # type: ignore[no-any-return]


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat_service  # type: ignore[no-any-return]


def get_kb_store(request: Request) -> KbStore:
    return request.app.state.kb_store  # type: ignore[no-any-return]


SettingsDep = Annotated[Settings, Depends(get_settings_dep)]
StoreDep = Annotated[ChatStore, Depends(get_store)]
ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
KbStoreDep = Annotated[KbStore, Depends(get_kb_store)]


async def get_principal(request: Request, settings: SettingsDep) -> Principal:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise Problem(
            401,
            "Unauthorized",
            type_slug="unauthorized",
            detail="A bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        return decode_customer_token(settings, token.strip())
    except AuthError as exc:
        raise Problem(
            401,
            "Unauthorized",
            type_slug="unauthorized",
            detail="The token is invalid or expired.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


PrincipalDep = Annotated[Principal, Depends(get_principal)]
