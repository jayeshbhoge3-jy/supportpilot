"""Application settings.

Every setting has a safe default except secrets. Production guards refuse to start
with placeholder secrets (PRD 13.4, 14.4, Appendix C).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- environment -----------------------------------------------------
    env: Literal["dev", "ci", "prod"] = "dev"
    demo_mode: bool = True
    llm_mode: Literal["live", "fake"] = "fake"
    log_level: str = "INFO"

    # --- data stores -----------------------------------------------------
    database_url: str = "postgresql+asyncpg://supportpilot:supportpilot@localhost:5433/supportpilot"
    redis_url: str = "redis://localhost:6380/0"
    chroma_url: str = "http://localhost:8001"
    checkpointer: Literal["postgres", "memory"] = "postgres"

    # --- auth ------------------------------------------------------------
    jwt_secret: SecretStr = SecretStr("dev-only-change-me-not-for-production")
    admin_session_secret: SecretStr = SecretStr("dev-only-change-me-not-for-production")
    jwt_ttl_minutes: int = 15
    jwt_refresh_ttl_minutes: int = 120
    admin_session_ttl_minutes: int = 480
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:3000"]

    # --- LLM providers ---------------------------------------------------
    groq_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    tier_router_chain: str = "groq:llama-3.1-8b-instant,gemini:gemini-2.0-flash"
    tier_agent_chain: str = (
        "groq:llama-3.3-70b-versatile,gemini:gemini-2.0-flash,"
        "openrouter:meta-llama/llama-3.3-70b-instruct:free"
    )
    tier_judge_chain: str = "gemini:gemini-2.0-flash"
    provider_timeout_s: int = 20
    provider_max_attempts: int = 2
    # provider:rpm:rpd, conservative free-tier windows (docs/free-tier-snapshot.md).
    provider_quotas: str = "groq:30:1000,gemini:10:250,openrouter:20:50"
    circuit_failure_threshold: int = 3
    circuit_window_s: int = 60
    circuit_open_s: int = 60

    # --- agent budgets and thresholds -----------------------------------
    max_tool_iterations: int = 4
    turn_token_budget: int = 12_000
    turn_time_budget_s: int = 25
    t_classify: float = 0.60
    t_conf: float = 0.65
    t_ground: float = 0.50
    # Cross-encoder logits are unbounded; this is calibrated on the labelled set
    # so all answerable questions pass and all unanswerable ones are rejected
    # (docs/evals/rerank-ablation.md). Baseline scoring keeps T_GROUND.
    t_ground_rerank: float = -6.5
    t_rrf_k: int = 60
    dense_n: int = 20
    bm25_n: int = 20
    rerank_n: int = 20
    final_k: int = 4
    rerank_enabled: bool = True
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # --- guardrails (PRD 10.3, Phase 7) ---------------------------------
    pii_use_presidio: bool = True
    pii_ner_enabled: bool = False
    output_guard_max_rewrites: int = 1
    guardrail_medium_margin: float = 0.05

    # --- limits and abuse control ---------------------------------------
    rate_limit_ip_per_min: int = 20
    rate_limit_customer_per_min: int = 10
    updates_rate_limit_per_min: int = 30
    admin_login_rate_limit_per_min: int = 5
    admin_runs_rate_limit_per_min: int = 120
    admin_escalations_rate_limit_per_min: int = 120
    admin_escalation_writes_rate_limit_per_min: int = 60
    daily_token_budget: int = 200_000
    retention_days: int = 14
    max_message_chars: int = 2_000
    max_upload_bytes: int = 2 * 1024 * 1024
    cache_ttl_faq_s: int = 86_400

    # --- observability ---------------------------------------------------
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    trace_sample_rate: float = 1.0
    sentry_dsn: str | None = None

    # --- deployment ------------------------------------------------------
    s3_backup_bucket: str | None = None
    aws_region: str = "ap-south-1"
    public_base_url: str | None = None

    # --- parsing helpers -------------------------------------------------
    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors(cls, value: object) -> object:
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                return json.loads(raw)
            return [part.strip() for part in raw.split(",") if part.strip()]
        return value

    @field_validator("trace_sample_rate")
    @classmethod
    def _valid_sample_rate(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("TRACE_SAMPLE_RATE must be between 0.0 and 1.0")
        return value

    @field_validator("cors_origins")
    @classmethod
    def _exact_cors_origins(cls, value: list[str]) -> list[str]:
        if any("*" in origin for origin in value):
            raise ValueError(
                "CORS_ORIGINS must be an exact origin allow-list; wildcards are not allowed"
            )
        return value

    def provider_key(self, provider: str) -> str | None:
        key = {
            "groq": self.groq_api_key,
            "gemini": self.gemini_api_key,
            "openrouter": self.openrouter_api_key,
        }.get(provider)
        return key.get_secret_value() if key else None

    @property
    def live_mode(self) -> bool:
        return self.llm_mode == "live"

    @model_validator(mode="after")
    def _prod_guards(self) -> Settings:
        if self.env == "prod":
            if self.jwt_secret.get_secret_value() in {
                "",
                "dev-only-change-me",
                "dev-only-change-me-not-for-production",
            }:
                raise ValueError("JWT_SECRET must be set in production")
            if self.admin_session_secret.get_secret_value() in {
                "",
                "dev-only-change-me",
                "dev-only-change-me-not-for-production",
            }:
                raise ValueError("ADMIN_SESSION_SECRET must be set in production")
            if not self.cors_origins:
                raise ValueError("CORS_ORIGINS is required in production")
            if self.llm_mode == "live" and not any(
                self.provider_key(p) for p in ("groq", "gemini", "openrouter")
            ):
                raise ValueError("live mode requires at least one provider API key")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
