"""Command Center composition root: fail-closed credentials, verifiers, hermetic demo build."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from factorymind.config import HarnessSettings
from factorymind.rbac import AuditEvent
from factorymind.streaming.console_app import (
    DEMO_APPROVAL_SECRET,
    DEMO_APPROVER_TOKEN,
    DEMO_OPERATOR_TOKEN,
    ConsoleSettings,
    _demo_telemetry,
    _Runtime,
    _RuntimeAudit,
    approver_verifier,
    build_console_app,
    operator_verifier,
    resolve_credentials,
)

LIVE_OK = {
    "ui_mode": "live",
    "ui_operator_tokens": {"operator-ana": SecretStr("op-" + "x" * 30)},
    "ui_approver_tokens": {"supervisor-li": SecretStr("ap-" + "y" * 30)},
    "approval_secret": SecretStr("live-approval-secret-0123456789abcdef"),
    "mes_url": "http://127.0.0.1:8765/mcp",
    "mes_agent_token": SecretStr("jwt"),
}


def settings(**overrides: object) -> ConsoleSettings:
    """Settings from explicit values only (validated by pydantic; no ``.env`` read)."""
    return ConsoleSettings(_env_file=None, **overrides)  # type: ignore[arg-type]


def test_demo_mode_uses_published_demo_credentials() -> None:
    creds = resolve_credentials(settings())
    assert creds.demo_defaults
    assert creds.approval_secret == DEMO_APPROVAL_SECRET
    assert operator_verifier(creds.operators)(DEMO_OPERATOR_TOKEN) == "demo-operator"
    custom = resolve_credentials(settings(ui_operator_tokens={"ana": SecretStr("tok")}))
    assert not custom.demo_defaults  # custom tokens are never advertised to the page


def test_live_mode_requires_every_credential() -> None:
    with pytest.raises(ValueError, match="FACTORYMIND_UI_OPERATOR_TOKENS") as info:
        resolve_credentials(settings(ui_mode="live"))
    for name in ("APPROVER_TOKENS", "APPROVAL_SECRET", "MES_URL", "MES_AGENT_TOKEN"):
        assert name in str(info.value)
    assert resolve_credentials(settings(**LIVE_OK)).demo_defaults is False


@pytest.mark.parametrize(
    "override",
    [
        {"ui_operator_tokens": {"ana": SecretStr(DEMO_OPERATOR_TOKEN)}},
        {"ui_approver_tokens": {"li": SecretStr(DEMO_APPROVER_TOKEN)}},
        {"ui_operator_tokens": {"ana": SecretStr("")}},
        {"approval_secret": DEMO_APPROVAL_SECRET},
    ],
)
def test_live_mode_refuses_demo_or_empty_secrets(override: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="refuses"):
        resolve_credentials(settings(**(LIVE_OK | override)))


def test_settings_parse_token_maps_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FACTORYMIND_UI_OPERATOR_TOKENS", '{"operator-ana": "s3cret"}')
    parsed = settings()
    assert parsed.ui_operator_tokens["operator-ana"].get_secret_value() == "s3cret"
    assert "s3cret" not in repr(parsed)


@pytest.mark.parametrize("token", [None, "", "wrong", DEMO_OPERATOR_TOKEN + " "])
def test_verifiers_deny_by_default(token: str | None) -> None:
    tokens = {"demo-operator": SecretStr(DEMO_OPERATOR_TOKEN)}
    assert operator_verifier(tokens)(token) is None
    assert approver_verifier(tokens)(token) is None
    assert operator_verifier({})(DEMO_OPERATOR_TOKEN) is None


def test_approver_verifier_grants_supervisor_scopes_only() -> None:
    principal = approver_verifier({"li": SecretStr("tok")})("tok")
    assert principal is not None
    assert principal.subject == "li"
    assert "workorder:approve" in principal.scopes
    assert "sop:write" not in principal.scopes


def test_runtime_audit_fails_closed_before_startup() -> None:
    event = AuditEvent.model_validate(
        {
            "occurred_at": "2026-01-01T00:00:00Z",
            "principal_subject": None,
            "tool": "approve_work_order",
            "scopes_required": ["workorder:approve"],
            "scopes_held": [],
            "args_sha256": "0" * 64,
            "decision": "deny",
            "reason": "no verified principal",
        }
    )
    with pytest.raises(RuntimeError, match="not open"):
        _RuntimeAudit(_Runtime()).record(event)


def test_demo_telemetry_is_generated_once_and_never_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "out" / "telemetry.jsonl"
    assert _demo_telemetry(path) == path
    first = path.read_bytes()
    assert b"CNC-04" in first
    path.write_text("kept", encoding="utf-8")
    _demo_telemetry(path)
    assert path.read_text(encoding="utf-8") == "kept"


def test_demo_app_starts_hermetically_and_serves_config(
    tmp_path: Path, telemetry_path: Path
) -> None:
    app = build_console_app(
        settings(
            ui_checkpointer="memory",
            telemetry_path=telemetry_path,
            demo_mes_db_path=tmp_path / "mes.sqlite3",
        ),
        HarnessSettings(_env_file=None),
        tracing=False,
    )
    with TestClient(app) as client:
        config = client.get("/api/console/config").json()
    assert config["mode"] == "demo"
    assert config["checkpointer"] == "memory"
    assert config["demo_operator_token"] == DEMO_OPERATOR_TOKEN
    assert config["token_budgets"]["telemetry_rca"] == 24_000
    assert (tmp_path / "mes.sqlite3").exists()
