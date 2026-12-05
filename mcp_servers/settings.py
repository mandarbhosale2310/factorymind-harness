"""Runtime configuration for the MCP servers (``FACTORYMIND_*`` env vars / ``.env``)."""

from __future__ import annotations

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

_DATA_OUT = Path(__file__).resolve().parent.parent / "data" / "out"


class McpSettings(BaseSettings):
    # extra="ignore" (not "forbid"): the shared .env also holds other services' variables.
    model_config = SettingsConfigDict(
        env_prefix="FACTORYMIND_", env_file=".env", extra="ignore", frozen=True
    )

    telemetry_path: Path = _DATA_OUT / "telemetry.jsonl"
    mes_db_path: Path = _DATA_OUT / "mes.sqlite3"
    approval_secret: SecretStr | None = None
    # JWT verification for the MES server's HTTP transport (principal + scopes).
    mcp_jwks_uri: str | None = None
    mcp_issuer: str | None = None
    mcp_audience: str | None = None
    mes_host: str = "127.0.0.1"
    mes_port: int = 8765
