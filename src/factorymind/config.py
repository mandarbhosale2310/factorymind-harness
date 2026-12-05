"""Harness runtime configuration (``FACTORYMIND_*`` env vars / ``.env``)."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from factorymind.guardrails.policy import MAX_HANDOFFS

_REPO_ROOT = Path(__file__).resolve().parents[2]


class HarnessSettings(BaseSettings):
    # extra="ignore" (not "forbid"): the shared .env also holds other services' variables.
    model_config = SettingsConfigDict(
        env_prefix="FACTORYMIND_", env_file=".env", extra="ignore", frozen=True
    )

    database_url: SecretStr = SecretStr(
        "postgresql://factorymind:factorymind@localhost:5432/factorymind"
    )
    qdrant_url: str = "http://localhost:6333"
    qdrant_sop_collection: str = Field(default="cnc_sops", pattern=r"^[A-Za-z0-9_\-]+$")
    sop_dir: Path = _REPO_ROOT / "docs" / "sops"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # Durable (git-ignored) model cache; fastembed's default is %TEMP%, which gets cleaned.
    embedding_cache_dir: Path = _REPO_ROOT / "data" / "out" / "models"
    # litellm model ids: cheap model for triage/routing/classification, frontier for RCA.
    light_model: str = "anthropic/claude-haiku-5-5"
    frontier_model: str = "anthropic/claude-opus-5-5"
    max_handoffs: int = Field(default=MAX_HANDOFFS, ge=1, le=MAX_HANDOFFS)
