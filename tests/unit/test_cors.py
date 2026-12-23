"""CORS and production guard checks (PRD 10.9 item 8)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from starlette.middleware.cors import CORSMiddleware

from supportpilot.api.main import create_app
from supportpilot.config import Settings


@pytest.mark.req("NFR-05")
def test_default_cors_is_exact_allow_list_without_wildcards() -> None:
    settings = Settings(env="ci")
    assert settings.cors_origins == ["http://localhost:3000"]

    app = create_app(settings)
    cors = next(
        middleware for middleware in app.user_middleware if middleware.cls is CORSMiddleware
    )
    assert cors.kwargs["allow_origins"] == ["http://localhost:3000"]
    assert cors.kwargs["allow_credentials"] is True
    assert "*" not in cors.kwargs["allow_methods"]
    assert "*" not in cors.kwargs["allow_headers"]
    assert set(cors.kwargs["allow_methods"]) == {"GET", "POST", "DELETE", "OPTIONS"}
    assert "Authorization" in cors.kwargs["allow_headers"]
    assert "Idempotency-Key" in cors.kwargs["allow_headers"]


def test_cors_origins_parses_comma_separated_exact_origins(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(env="ci", cors_origins="https://app.example.com, http://localhost:3000")
    assert settings.cors_origins == ["https://app.example.com", "http://localhost:3000"]

    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:3000,https://support.example.com")
    from_env = Settings(env="ci")
    assert from_env.cors_origins == ["http://localhost:3000", "https://support.example.com"]


@pytest.mark.parametrize(
    "value",
    ["*", "https://*.example.com", '["https://app.example.com", "*"]'],
)
def test_cors_rejects_wildcards(value: str) -> None:
    with pytest.raises(ValidationError, match="exact origin allow-list"):
        Settings(env="ci", cors_origins=value)


@pytest.mark.req("NFR-05")
def test_production_requires_cors_origins_and_secrets() -> None:
    with pytest.raises(ValidationError, match="CORS_ORIGINS"):
        Settings(
            env="prod",
            jwt_secret="a-real-production-jwt-secret-value",  # noqa: S106 - test secret
            admin_session_secret="a-real-production-admin-secret-value",  # noqa: S106 - test secret
            cors_origins=[],
        )

    settings = Settings(
        env="prod",
        jwt_secret="a-real-production-jwt-secret-value",  # noqa: S106 - test secret
        admin_session_secret="a-real-production-admin-secret-value",  # noqa: S106 - test secret
        cors_origins=["https://support.example.com"],
    )
    assert settings.cors_origins == ["https://support.example.com"]


def test_production_rejects_placeholder_secrets_and_live_without_provider_key() -> None:
    real_jwt = "a-real-production-jwt-secret-value"
    real_admin = "a-real-production-admin-secret-value"

    with pytest.raises(ValidationError, match="JWT_SECRET must be set in production"):
        Settings(
            env="prod",
            admin_session_secret=real_admin,
            cors_origins=["https://support.example.com"],
        )
    with pytest.raises(ValidationError, match="ADMIN_SESSION_SECRET must be set in production"):
        Settings(
            env="prod",
            jwt_secret=real_jwt,
            cors_origins=["https://support.example.com"],
        )
    with pytest.raises(ValidationError, match="live mode requires at least one provider API key"):
        Settings(
            env="prod",
            jwt_secret=real_jwt,
            admin_session_secret=real_admin,
            cors_origins=["https://support.example.com"],
            llm_mode="live",
        )
