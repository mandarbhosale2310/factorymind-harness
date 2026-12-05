"""State-mutating MES dispatch MCP server.

Tool ``create_maintenance_work_order`` (MUTATE) runs only when *all* of these hold:

1. RBAC: a verified principal (from the request's access token, never from tool arguments)
   holds ``workorder:write`` — enforced by ``@requires_scopes``, audited allow/deny.
2. Approval: ``approval_token`` is a valid HMAC-signed human approval bound to this action and
   machine, unexpired — audited allow/deny.
3. Single use: the token's nonce has never been used (UNIQUE constraint, same transaction as
   the work-order insert).

Run (HTTP + JWT auth):  uv run python -m mcp_servers.mes_dispatch_mcp
"""

# No `from __future__ import annotations`: FastMCP introspects the RBAC-wrapped tool's
# signature, and concrete annotation objects avoid string resolution across modules.

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastmcp import FastMCP
from fastmcp.server.auth import AuthProvider
from opentelemetry import trace
from pydantic import SecretStr

from factorymind.rbac import (
    ApprovalClaims,
    ApprovalTokenError,
    AuditEvent,
    AuditSink,
    PermissionDenied,
    PrincipalResolver,
    args_sha256,
    current_principal,
    principal_from_request,
    requires_scopes,
    verify_approval_token,
)
from mcp_servers.schemas import WorkOrderReceipt, WorkOrderRequest
from mcp_servers.settings import McpSettings

_tracer = trace.get_tracer("factorymind.mcp.mes_dispatch")

TOOL_NAME = "create_maintenance_work_order"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS work_orders (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    machine_id         TEXT NOT NULL,
    title              TEXT NOT NULL,
    description        TEXT NOT NULL,
    priority           TEXT NOT NULL,
    work_type          TEXT NOT NULL,
    sop_id             TEXT,
    related_alarm_code TEXT,
    status             TEXT NOT NULL,
    created_by         TEXT NOT NULL,
    approved_by        TEXT NOT NULL,
    created_at         TEXT NOT NULL,
    approval_nonce     TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS audit_log (
    event_id          TEXT PRIMARY KEY,
    occurred_at       TEXT NOT NULL,
    principal_subject TEXT,
    tool              TEXT NOT NULL,
    scopes_required   TEXT NOT NULL,
    scopes_held       TEXT NOT NULL,
    args_sha256       TEXT NOT NULL,
    decision          TEXT NOT NULL,
    reason            TEXT NOT NULL,
    trace_id          TEXT
);
"""


class ApprovalReplayError(Exception):
    """The approval token's nonce has already been consumed."""


class MesDatabase:
    """Local SQLite MES store. One short-lived connection per operation."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._tx() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path)) as conn, conn:
            yield conn

    def insert_work_order(
        self,
        request: WorkOrderRequest,
        *,
        created_by: str,
        claims: ApprovalClaims,
        created_at: datetime,
    ) -> WorkOrderReceipt:
        try:
            with self._tx() as conn:
                cur = conn.execute(
                    "INSERT INTO work_orders (machine_id, title, description, priority, "
                    "work_type, sop_id, related_alarm_code, status, created_by, approved_by, "
                    "created_at, approval_nonce) VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?, ?)",
                    (
                        request.machine_id,
                        request.title,
                        request.description,
                        request.priority,
                        request.work_type,
                        request.sop_id,
                        request.related_alarm_code,
                        created_by,
                        claims.approver_id,
                        created_at.isoformat(),
                        claims.nonce,
                    ),
                )
                row_id = cur.lastrowid
        except sqlite3.IntegrityError as exc:
            raise ApprovalReplayError("approval token already used") from exc
        if row_id is None:  # pragma: no cover - sqlite always sets lastrowid on INSERT
            raise RuntimeError("work order insert returned no id")
        return WorkOrderReceipt(
            work_order_id=f"WO-{row_id:06d}",
            machine_id=request.machine_id,
            title=request.title,
            priority=request.priority,
            work_type=request.work_type,
            status="open",
            created_by=created_by,
            approved_by=claims.approver_id,
            created_at=created_at,
        )

    def count_work_orders(self) -> int:
        with self._tx() as conn:
            (n,) = conn.execute("SELECT COUNT(*) FROM work_orders").fetchone()
            return int(n)


class SqliteAuditSink:
    """Persists audit events to the MES database's ``audit_log`` table."""

    def __init__(self, db: MesDatabase) -> None:
        self._db = db

    def record(self, event: AuditEvent) -> None:
        with closing(sqlite3.connect(self._db.path)) as conn, conn:
            conn.execute(
                "INSERT INTO audit_log VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    str(event.event_id),
                    event.occurred_at.isoformat(),
                    event.principal_subject,
                    event.tool,
                    ",".join(event.scopes_required),
                    ",".join(event.scopes_held),
                    event.args_sha256,
                    event.decision,
                    event.reason,
                    event.trace_id,
                ),
            )


def _utc_now() -> datetime:
    return datetime.now(UTC)


def build_mes_server(
    *,
    db: MesDatabase,
    approval_secret: SecretStr,
    audit: AuditSink,
    resolver: PrincipalResolver = principal_from_request,
    clock: Callable[[], datetime] = _utc_now,
    auth: AuthProvider | None = None,
) -> FastMCP:
    mcp = FastMCP("factorymind-mes-dispatch", auth=auth)

    def audit_approval(request: WorkOrderRequest, decision: bool, reason: str) -> None:
        principal = current_principal()
        ctx = trace.get_current_span().get_span_context()
        audit.record(
            AuditEvent(
                occurred_at=clock(),
                principal_subject=principal.subject,
                tool=TOOL_NAME,
                scopes_required=("workorder:write",),
                scopes_held=tuple(sorted(principal.scopes)),
                args_sha256=args_sha256(request.model_dump(mode="json")),
                decision="allow" if decision else "deny",
                reason=f"approval: {reason}",
                trace_id=format(ctx.trace_id, "032x") if ctx.is_valid else None,
            )
        )

    @mcp.tool(
        name=TOOL_NAME,
        annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False},
    )
    @requires_scopes("workorder:write", resolver=resolver, audit=audit, clock=clock)
    async def create_maintenance_work_order(request: WorkOrderRequest) -> WorkOrderReceipt:
        """Create an MES maintenance work order. Requires the `workorder:write` scope and a
        signed, unexpired, single-use human approval token for this machine."""
        with _tracer.start_as_current_span(f"mcp.tool.{TOOL_NAME}") as span:
            span.set_attribute("tool.name", TOOL_NAME)
            span.set_attribute("machine_id", request.machine_id)
            now = clock()
            try:
                claims = verify_approval_token(
                    request.approval_token.get_secret_value(),
                    approval_secret,
                    now=now,
                    action="workorder:create",
                    machine_id=request.machine_id,
                )
                receipt = db.insert_work_order(
                    request,
                    created_by=current_principal().subject,
                    claims=claims,
                    created_at=now,
                )
            except (ApprovalTokenError, ApprovalReplayError) as exc:
                span.set_attribute("rbac.decision", "deny")
                audit_approval(request, False, str(exc))
                raise PermissionDenied(f"permission denied for {TOOL_NAME}: {exc}") from exc
            span.set_attribute("rbac.decision", "allow")
            audit_approval(request, True, f"approved by {claims.approver_id}")
            return receipt

    return mcp


def main() -> None:
    settings = McpSettings()
    if settings.approval_secret is None:
        raise SystemExit("FACTORYMIND_APPROVAL_SECRET is required")
    if not settings.mcp_jwks_uri:
        raise SystemExit(
            "FACTORYMIND_MCP_JWKS_URI is required: mutating tools need verified "
            "principals, so the MES server will not start unauthenticated"
        )
    from fastmcp.server.auth.providers.jwt import JWTVerifier

    db = MesDatabase(settings.mes_db_path)
    server = build_mes_server(
        db=db,
        approval_secret=settings.approval_secret,
        audit=SqliteAuditSink(db),
        auth=JWTVerifier(
            jwks_uri=settings.mcp_jwks_uri,
            issuer=settings.mcp_issuer,
            audience=settings.mcp_audience,
        ),
    )
    server.run(transport="http", host=settings.mes_host, port=settings.mes_port)


if __name__ == "__main__":
    main()
