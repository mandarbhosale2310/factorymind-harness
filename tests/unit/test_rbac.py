from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import SecretStr

from factorymind.rbac import (
    ROLE_SCOPES,
    ApprovalClaims,
    ApprovalTokenError,
    AuditEvent,
    InMemoryAuditSink,
    PermissionDenied,
    Principal,
    current_principal,
    issue_approval_token,
    requires_scopes,
    verify_approval_token,
)

NOW = datetime(2026, 1, 1, 8, tzinfo=UTC)
SECRET = SecretStr("unit-test-secret-0123456789abcdefgh")
OPERATOR = Principal(subject="op", scopes=frozenset({"workorder:write"}))


def _claims(ttl: timedelta = timedelta(minutes=5)) -> ApprovalClaims:
    return ApprovalClaims(
        action="workorder:create",
        machine_id="CNC-01",
        approver_id="sup",
        issued_at=NOW,
        expires_at=NOW + ttl,
        nonce=uuid.uuid4().hex,
    )


def test_decorator_rejects_bad_declarations() -> None:
    audit = InMemoryAuditSink()
    with pytest.raises(ValueError, match="at least one"):
        requires_scopes(resolver=lambda: OPERATOR, audit=audit)
    with pytest.raises(ValueError, match="unknown scopes"):
        requires_scopes("*", resolver=lambda: OPERATOR, audit=audit)  # type: ignore[arg-type]


async def test_guard_allows_exposes_principal_and_audits() -> None:
    audit = InMemoryAuditSink()

    @requires_scopes("workorder:write", resolver=lambda: OPERATOR, audit=audit)
    async def tool(x: int) -> str:
        return current_principal().subject * x

    assert await tool(x=2) == "opop"
    assert getattr(tool, "__required_scopes__") == frozenset({"workorder:write"})  # noqa: B009
    (event,) = audit.events
    assert (event.decision, event.principal_subject, event.tool) == ("allow", "op", "tool")
    with pytest.raises(PermissionDenied):
        current_principal()  # context is reset after the call


async def test_guard_denies_when_resolver_fails() -> None:
    audit = InMemoryAuditSink()

    def broken() -> Principal | None:
        raise RuntimeError("token verification backend down")

    @requires_scopes("workorder:write", resolver=broken, audit=audit)
    async def tool() -> None:  # pragma: no cover - must never run
        raise AssertionError

    with pytest.raises(PermissionDenied, match="no verified principal"):
        await tool()
    assert audit.events[0].decision == "deny"


async def test_guard_fails_closed_when_audit_fails() -> None:
    ran = False

    class BrokenSink:
        def record(self, event: AuditEvent) -> None:
            raise OSError("audit store unavailable")

    @requires_scopes("workorder:write", resolver=lambda: OPERATOR, audit=BrokenSink())
    async def tool() -> None:
        nonlocal ran
        ran = True

    with pytest.raises(OSError, match="audit store"):
        await tool()
    assert not ran


def test_approval_round_trip_and_bindings() -> None:
    token = issue_approval_token(_claims(), SECRET)
    claims = verify_approval_token(
        token, SECRET, now=NOW, action="workorder:create", machine_id="CNC-01"
    )
    assert claims.approver_id == "sup"
    with pytest.raises(ApprovalTokenError, match="different machine"):
        verify_approval_token(
            token, SECRET, now=NOW, action="workorder:create", machine_id="CNC-02"
        )
    with pytest.raises(ApprovalTokenError, match="expired"):
        verify_approval_token(
            token,
            SECRET,
            now=NOW + timedelta(minutes=5),
            action="workorder:create",
            machine_id="CNC-01",
        )


def test_approval_issue_guards() -> None:
    with pytest.raises(ValueError, match="TTL"):
        issue_approval_token(_claims(ttl=timedelta(hours=2)), SECRET)
    with pytest.raises(ValueError, match="at least 32"):
        issue_approval_token(_claims(), SecretStr("short"))


def test_only_human_supervisors_may_approve_work_orders() -> None:
    holders = {role for role, scopes in ROLE_SCOPES.items() if "workorder:approve" in scopes}
    assert holders == {"maintenance_supervisor"}
