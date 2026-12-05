"""Scripted, hermetic harness world shared by workflow tests and the eval tiers.

Models are scripted (``ScriptedLLM``), MCP servers run in-memory through FastMCP, SOPs are
indexed into an in-memory Qdrant with a hashing embedder.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastmcp import Client, FastMCP
from fastmcp.server.middleware import Middleware
from pydantic import SecretStr
from qdrant_client import QdrantClient

from factorymind.graph.router import ChatMessage, ModelRouter
from factorymind.graph.workflow import FastMCPToolCaller, RetryPolicy, WorkflowDeps
from factorymind.rbac import (
    ROLE_SCOPES,
    ApprovalClaims,
    InMemoryAuditSink,
    Principal,
    issue_approval_token,
)
from factorymind.retrieval.hybrid_rag import HashingEmbedder, HybridRetriever, load_sop_chunks
from mcp_servers.mes_dispatch_mcp import MesDatabase, build_mes_server
from mcp_servers.telemetry_mcp import TelemetryStore, build_telemetry_server
from tests.fakes import ScriptedLLM, schema_title

SOP_DIR = Path(__file__).resolve().parents[1] / "docs" / "sops"
NOW = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
SECRET = SecretStr("test-approval-secret-0123456789abcdef")
LIGHT, FRONTIER = "light/test-small", "frontier/test-big"
MAINTENANCE_AGENT = Principal(subject="agent-maintenance", scopes=ROLE_SCOPES["maintenance_agent"])
REQUEST = (
    "CNC-02 tripped VIB-HI this morning. Check the telemetry, find the SOP and the "
    "replacement bearing BRG-7208-C3, and raise a work order."
)
#: Retries for tests: no backoff; a generous timeout so a loaded machine never causes a
#: spurious retry (timeout tests set their own tight policy).
FAST_RETRY = RetryPolicy(attempts=3, timeout_s=5.0, backoff_s=0.0)

Responder = Callable[[str, Sequence[ChatMessage]], str]


def progress_router(_model: str, messages: Sequence[ChatMessage]) -> str:
    """Scripted models: the supervisor walks telemetry -> SOP -> dispatch -> finish,
    skipping any worker reported as degraded."""
    title, user = schema_title(messages), messages[1].content
    if title == "RouteDecision":
        for worker in ("telemetry_rca", "sop_rag", "mes_dispatch"):
            if f"- {worker}: not run" in user:
                return f'{{"next": "{worker}", "rationale": "{worker} still needed"}}'
        return '{"next": "finish", "rationale": "done"}'
    if title == "RcaFinding":
        return (
            '{"machine_id": "CNC-02", "probable_cause": "bearing_wear", "confidence": 0.9,'
            ' "evidence": "VIB-HI sustained above 7.1 mm/s", "recommended_sop_id": "SOP-CNC-004"}'
        )
    if title == "SopAnswer":
        return (
            '{"answer": "Stop, request LOTO, raise a High priority bearing inspection; '
            'order BRG-7208-C3 as a matched pair.", "cited_sop_ids": ["SOP-CNC-004"]}'
        )
    if title == "WorkOrderDraft":
        return (
            '{"machine_id": "CNC-02", "title": "Inspect spindle bearings", '
            '"description": "VIB-HI per SOP-CNC-004; replace BRG-7208-C3 pair if worn.", '
            '"priority": "high", "work_type": "corrective", "sop_id": "SOP-CNC-004", '
            '"related_alarm_code": "VIB-HI"}'
        )
    raise AssertionError(f"unexpected schema {title}")


def build_sop_retriever(collection: str = "wf_sops") -> HybridRetriever:
    r = HybridRetriever(QdrantClient(location=":memory:"), HashingEmbedder(seed=42), collection)
    r.index(load_sop_chunks(SOP_DIR))
    return r


@dataclass
class Harness:
    llm: ScriptedLLM
    deps: WorkflowDeps
    db: MesDatabase
    audit: InMemoryAuditSink
    telemetry_server: FastMCP
    mes_server: FastMCP

    def tasks_by_model(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        for call in self.llm.calls:
            out.setdefault(call.model, set()).add(schema_title(call.messages))
        return out


def build_harness(
    *,
    workdir: Path,
    telemetry_path: Path,
    retriever: HybridRetriever,
    responder: Responder = progress_router,
    tokens_per_call: tuple[int, int] = (50, 20),
    retry: RetryPolicy = FAST_RETRY,
    telemetry_middleware: Sequence[Middleware] = (),
) -> Harness:
    llm = ScriptedLLM(responder, tokens_per_call=tokens_per_call)
    db = MesDatabase(workdir / f"mes-{uuid.uuid4().hex[:8]}.sqlite3")
    audit = InMemoryAuditSink()
    mes_server = build_mes_server(
        db=db,
        approval_secret=SECRET,
        audit=audit,
        resolver=lambda: MAINTENANCE_AGENT,
        clock=lambda: NOW,
    )
    telemetry_server = build_telemetry_server(TelemetryStore(telemetry_path))
    for mw in telemetry_middleware:
        telemetry_server.add_middleware(mw)
    deps = WorkflowDeps(
        router=ModelRouter(llm, light_model=LIGHT, frontier_model=FRONTIER),
        retriever=retriever,
        telemetry=FastMCPToolCaller(lambda: Client(telemetry_server), server="telemetry"),
        mes=FastMCPToolCaller(lambda: Client(mes_server), server="mes_dispatch"),
        retry=retry,
    )
    return Harness(llm, deps, db, audit, telemetry_server, mes_server)


def approval(machine_id: str = "CNC-02") -> SecretStr:
    claims = ApprovalClaims(
        action="workorder:create",
        machine_id=machine_id,
        approver_id="supervisor-li",
        issued_at=NOW - timedelta(minutes=1),
        expires_at=NOW + timedelta(minutes=14),
        nonce=uuid.uuid4().hex,
    )
    return SecretStr(issue_approval_token(claims, SECRET))


def thread() -> str:
    return f"test-{uuid.uuid4()}"
