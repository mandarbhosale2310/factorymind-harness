"""Hermetic tests for the telemetry (read) and MES dispatch (mutate) MCP servers.

Servers are exercised through FastMCP's in-memory client, so input-schema validation,
RBAC, approval verification and persistence run exactly as on a real tool call.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from fastmcp.server.auth import AccessToken
from pydantic import SecretStr, ValidationError

from data.synthetic_telemetry import generate_readings, write_jsonl
from factorymind.rbac import (
    ROLE_SCOPES,
    ApprovalClaims,
    InMemoryAuditSink,
    Principal,
    issue_approval_token,
    principal_from_access_token,
)
from mcp_servers.mes_dispatch_mcp import MesDatabase, SqliteAuditSink, build_mes_server
from mcp_servers.schemas import (
    AnomalyQuery,
    AnomalyReport,
    TelemetryQuery,
    TelemetryWindow,
    WorkOrderReceipt,
    WorkOrderRequest,
)
from mcp_servers.telemetry_mcp import TelemetryStore, build_telemetry_server

START = datetime(2026, 1, 1, tzinfo=UTC)
NOW = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
SECRET = SecretStr("test-approval-secret-0123456789abcdef")

# ======================================================================= telemetry_mcp


@pytest.fixture(scope="module")
def telemetry_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("telemetry") / "telemetry.jsonl"
    write_jsonl(generate_readings(n_machines=5, hours=1, interval_s=10, seed=7), path)
    return path


@pytest.fixture
async def telemetry_client(telemetry_path: Path) -> AsyncIterator[Client[Any]]:
    async with Client(build_telemetry_server(TelemetryStore(telemetry_path))) as client:
        yield client


async def test_get_machine_telemetry_returns_typed_window(
    telemetry_client: Client[Any],
) -> None:
    result = await telemetry_client.call_tool(
        "get_machine_telemetry", {"query": {"machine_id": "CNC-01"}}
    )
    window = TelemetryWindow.model_validate(result.structured_content)
    assert window.machine_id == "CNC-01"
    assert window.count == len(window.readings) == 360  # 1 h at 10 s
    assert not window.truncated
    assert all(r.machine_id == "CNC-01" for r in window.readings)
    timestamps = [r.timestamp for r in window.readings]
    assert timestamps == sorted(timestamps)


async def test_get_machine_telemetry_time_window_and_limit(
    telemetry_client: Client[Any],
) -> None:
    start, end = START + timedelta(minutes=10), START + timedelta(minutes=20)
    result = await telemetry_client.call_tool(
        "get_machine_telemetry",
        {
            "query": {
                "machine_id": "CNC-02",
                "start": start.isoformat(),
                "end": end.isoformat(),
                "limit": 10,
            }
        },
    )
    window = TelemetryWindow.model_validate(result.structured_content)
    assert window.count == 10
    assert window.truncated  # 60 readings in window, limited to 10
    assert all(start <= r.timestamp < end for r in window.readings)


async def test_detect_anomalies_matches_injected_faults(telemetry_client: Client[Any]) -> None:
    result = await telemetry_client.call_tool("detect_anomalies", {"query": {}})
    report = AnomalyReport.model_validate(result.structured_content)
    assert report.machines_scanned == ("CNC-01", "CNC-02", "CNC-03", "CNC-04", "CNC-05")
    assert report.readings_scanned == 5 * 360

    alarms = {
        (f.machine_id, f.alarm_code, f.suspected_cause, f.sop_id)
        for f in report.findings
        if f.severity == "alarm"
    }
    assert ("CNC-02", "VIB-HI", "bearing_wear", "SOP-CNC-004") in alarms
    assert ("CNC-03", "CLNT-LOW", "coolant_failure", "SOP-CNC-003") in alarms
    assert ("CNC-04", "TOOL-BRK", "tool_breakage", "SOP-CNC-002") in alarms
    assert ("CNC-05", "SPDL-OVERTEMP", "thermal_drift", "SOP-CNC-001") in alarms
    assert not [f for f in report.findings if f.machine_id == "CNC-01"]  # healthy machine


async def test_detect_anomalies_single_machine(telemetry_client: Client[Any]) -> None:
    result = await telemetry_client.call_tool(
        "detect_anomalies", {"query": {"machine_id": "CNC-02"}}
    )
    report = AnomalyReport.model_validate(result.structured_content)
    assert report.machines_scanned == ("CNC-02",)
    assert {f.machine_id for f in report.findings} == {"CNC-02"}
    alarm = next(f for f in report.findings if f.severity == "alarm")
    assert alarm.peak_value > alarm.threshold
    assert alarm.first_seen <= alarm.last_seen


@pytest.mark.parametrize(
    "query",
    [
        {"machine_id": "MILL-7"},  # bad id pattern
        {"machine_id": "CNC-01", "limit": 0},  # out of bounds
        {"machine_id": "CNC-01", "unexpected": True},  # extra field
        {"machine_id": "CNC-01", "start": "2026-01-01T00:00:00"},  # naive timestamp
        {
            "machine_id": "CNC-01",
            "start": "2026-01-01T01:00:00Z",
            "end": "2026-01-01T00:00:00Z",
        },  # start after end
    ],
)
async def test_telemetry_rejects_invalid_queries(
    telemetry_client: Client[Any], query: dict[str, object]
) -> None:
    with pytest.raises(ToolError):
        await telemetry_client.call_tool("get_machine_telemetry", {"query": query})


async def test_unknown_machine_and_missing_dataset(
    telemetry_client: Client[Any], tmp_path: Path
) -> None:
    with pytest.raises(ToolError, match="unknown machine_id"):
        await telemetry_client.call_tool(
            "get_machine_telemetry", {"query": {"machine_id": "CNC-99"}}
        )
    server = build_telemetry_server(TelemetryStore(tmp_path / "missing.jsonl"))
    async with Client(server) as client:
        with pytest.raises(ToolError, match="dataset not found"):
            await client.call_tool("detect_anomalies", {"query": {}})


async def test_telemetry_tools_are_read_only(telemetry_client: Client[Any]) -> None:
    tools = {t.name: t for t in await telemetry_client.list_tools()}
    assert set(tools) == {"get_machine_telemetry", "detect_anomalies"}
    for tool in tools.values():
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True


def test_query_models_are_strict() -> None:
    with pytest.raises(ValidationError):
        TelemetryQuery.model_validate({"machine_id": "CNC-01", "limit": 5001})
    with pytest.raises(ValidationError):
        AnomalyQuery.model_validate({"machine_id": "cnc-1"})
    q = TelemetryQuery(machine_id="CNC-01")
    with pytest.raises(ValidationError):
        q.limit = 5  # type: ignore[misc]  # frozen


# ==================================================================== mes_dispatch_mcp

OPERATOR = Principal(subject="operator-ana", scopes=ROLE_SCOPES["operator"])
TRIAGE = Principal(subject="agent-triage", scopes=ROLE_SCOPES["triage_agent"])


def make_token(
    *,
    machine_id: str = "CNC-02",
    approver_id: str = "supervisor-li",
    issued_at: datetime = NOW - timedelta(minutes=1),
    ttl: timedelta = timedelta(minutes=15),
    secret: SecretStr = SECRET,
) -> str:
    claims = ApprovalClaims(
        action="workorder:create",
        machine_id=machine_id,
        approver_id=approver_id,
        issued_at=issued_at,
        expires_at=issued_at + ttl,
        nonce=uuid.uuid4().hex,
    )
    return issue_approval_token(claims, secret)


def wo_args(token: str | None, machine_id: str = "CNC-02") -> dict[str, object]:
    request: dict[str, object] = {
        "machine_id": machine_id,
        "title": "Inspect spindle bearings",
        "description": "VIB-HI alarm sustained; follow SOP-CNC-004 bearing assessment.",
        "priority": "high",
        "work_type": "corrective",
        "sop_id": "SOP-CNC-004",
        "related_alarm_code": "VIB-HI",
    }
    if token is not None:
        request["approval_token"] = token
    return {"request": request}


class MesHarness:
    def __init__(self, tmp_path: Path, principal: Principal | None) -> None:
        self.db = MesDatabase(tmp_path / "mes.sqlite3")
        self.audit = InMemoryAuditSink()
        self.principal = principal
        self.resolver_calls = 0

        def resolver() -> Principal | None:
            self.resolver_calls += 1
            return self.principal

        self.server = build_mes_server(
            db=self.db,
            approval_secret=SECRET,
            audit=self.audit,
            resolver=resolver,
            clock=lambda: NOW,
        )

    async def call(self, args: dict[str, object]) -> WorkOrderReceipt:
        async with Client(self.server) as client:
            result = await client.call_tool("create_maintenance_work_order", args)
        return WorkOrderReceipt.model_validate(result.structured_content)


MesFactory = Callable[[Principal | None], MesHarness]


@pytest.fixture
def mes(tmp_path: Path) -> MesFactory:
    return lambda principal: MesHarness(tmp_path, principal)


async def test_authorized_approved_write_succeeds(mes: MesFactory) -> None:
    h = mes(OPERATOR)
    receipt = await h.call(wo_args(make_token()))
    assert receipt.work_order_id == "WO-000001"
    assert receipt.created_by == "operator-ana"
    assert receipt.approved_by == "supervisor-li"
    assert receipt.status == "open"
    assert h.db.count_work_orders() == 1
    assert [e.decision for e in h.audit.events] == ["allow", "allow"]
    assert h.audit.events[0].scopes_required == ("workorder:write",)


async def test_missing_approval_token_is_rejected(mes: MesFactory) -> None:
    h = mes(OPERATOR)
    with pytest.raises(ToolError):
        await h.call(wo_args(None))
    with pytest.raises(ToolError):
        await h.call(wo_args(""))  # empty token
    assert h.db.count_work_orders() == 0


@pytest.mark.parametrize(
    ("token_factory", "reason"),
    [
        (
            lambda: make_token(secret=SecretStr("an-attacker-secret-0123456789abcdef")),
            "signature invalid",
        ),
        (
            lambda: make_token(issued_at=NOW - timedelta(hours=1), ttl=timedelta(minutes=30)),
            "expired",
        ),
        (lambda: make_token(machine_id="CNC-03"), "different machine"),
        (lambda: "not-a-token", "malformed"),
        (lambda: "eyJ2IjoxfQ." + make_token().split(".")[1], "signature invalid"),  # tampered
    ],
)
async def test_invalid_approval_token_is_denied_and_audited(
    mes: MesFactory, token_factory: Callable[[], str], reason: str
) -> None:
    h = mes(OPERATOR)
    token = token_factory()
    with pytest.raises(ToolError, match=reason):
        await h.call(wo_args(token))
    assert h.db.count_work_orders() == 0
    last = h.audit.events[-1]
    assert last.decision == "deny"
    assert reason in last.reason
    assert token not in last.model_dump_json()  # raw secret never audited


async def test_approval_token_is_single_use(mes: MesFactory) -> None:
    h = mes(OPERATOR)
    token = make_token()
    await h.call(wo_args(token))
    with pytest.raises(ToolError, match="already used"):
        await h.call(wo_args(token))
    assert h.db.count_work_orders() == 1
    assert h.audit.events[-1].decision == "deny"


async def test_write_without_principal_is_denied_and_audited(mes: MesFactory) -> None:
    h = mes(None)
    with pytest.raises(ToolError, match="no verified principal"):
        await h.call(wo_args(make_token()))
    assert h.db.count_work_orders() == 0
    (event,) = h.audit.events
    assert event.decision == "deny"
    assert event.principal_subject is None


async def test_write_without_scope_is_denied_and_audited(mes: MesFactory) -> None:
    h = mes(TRIAGE)  # read-only agent, valid approval token is not enough
    with pytest.raises(ToolError, match="missing scopes: workorder:write"):
        await h.call(wo_args(make_token()))
    assert h.db.count_work_orders() == 0
    (event,) = h.audit.events
    assert event.decision == "deny"
    assert event.principal_subject == "agent-triage"
    assert "workorder:write" not in event.scopes_held


async def test_principal_is_resolved_on_every_call(mes: MesFactory) -> None:
    h = mes(OPERATOR)
    await h.call(wo_args(make_token()))
    h.principal = TRIAGE  # scopes revoked between calls must take effect immediately
    with pytest.raises(ToolError, match="missing scopes"):
        await h.call(wo_args(make_token()))
    assert h.resolver_calls == 2


async def test_sqlite_audit_sink_persists_decisions(tmp_path: Path) -> None:
    db = MesDatabase(tmp_path / "mes.sqlite3")
    server = build_mes_server(
        db=db,
        approval_secret=SECRET,
        audit=SqliteAuditSink(db),
        resolver=lambda: None,
        clock=lambda: NOW,
    )
    async with Client(server) as client:
        with pytest.raises(ToolError):
            await client.call_tool("create_maintenance_work_order", wo_args(make_token()))
    import sqlite3

    with sqlite3.connect(db.path) as conn:
        rows = conn.execute("SELECT decision, principal_subject FROM audit_log").fetchall()
    assert rows == [("deny", None)]


def test_work_order_request_schema_is_strict() -> None:
    base = wo_args(make_token())["request"]
    assert isinstance(base, dict)
    WorkOrderRequest.model_validate(base)
    for bad in (
        {"priority": "urgent"},
        {"title": "x"},
        {"machine_id": "CNC-2"},
        {"approved_by": "me"},
        {"sop_id": "SOP-9"},
    ):
        with pytest.raises(ValidationError):
            WorkOrderRequest.model_validate({**base, **bad})
    assert "test-approval" not in repr(WorkOrderRequest.model_validate(base))


def test_access_token_mapping_drops_wildcards_and_expired() -> None:
    token = AccessToken(
        token="t",  # noqa: S106 - fake test token
        client_id="svc",
        scopes=["*", "workorder:write"],
        subject="operator-ana",
    )
    principal = principal_from_access_token(token)
    assert principal == Principal(subject="operator-ana", scopes=frozenset({"workorder:write"}))
    expired = AccessToken(
        token="t",  # noqa: S106 - fake test token
        client_id="svc",
        scopes=["workorder:write"],
        expires_at=int(NOW.timestamp()) - 1,
    )
    assert principal_from_access_token(expired, now=NOW) is None
    assert principal_from_access_token(None) is None
