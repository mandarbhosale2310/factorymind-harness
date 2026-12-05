"""Principals, scopes and the ``@requires_scopes`` guard for mutating MCP tools."""

from __future__ import annotations

import functools
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, Final, Literal, ParamSpec, TypeGuard, TypeVar, get_args

from fastmcp.exceptions import ToolError
from fastmcp.server.auth import AccessToken
from fastmcp.server.dependencies import get_access_token
from opentelemetry import trace
from pydantic import BaseModel, ConfigDict, Field

from factorymind.rbac.audit import AuditEvent, AuditSink, args_sha256

Scope = Literal[
    "telemetry:read",
    "sop:read",
    "workorder:write",
    "workorder:approve",  # human approval of an agent-drafted work order (supervisors only)
    "machine:setpoint:write",  # safety-critical: also needs LangGraph interrupt approval
    "machine:lockout",  # safety-critical: also needs LangGraph interrupt approval
    "sop:write",
]
KNOWN_SCOPES: Final[frozenset[str]] = frozenset(get_args(Scope))

Role = Literal[
    "triage_agent", "sop_agent", "maintenance_agent", "operator", "maintenance_supervisor"
]

# Least-privilege scope sets: the single source of truth for who may do what.
ROLE_SCOPES: Final[Mapping[Role, frozenset[Scope]]] = {
    "triage_agent": frozenset({"telemetry:read", "sop:read"}),
    "sop_agent": frozenset({"telemetry:read", "sop:read"}),
    "maintenance_agent": frozenset({"telemetry:read", "sop:read", "workorder:write"}),
    "operator": frozenset({"telemetry:read", "sop:read", "workorder:write"}),
    "maintenance_supervisor": frozenset(
        {
            "telemetry:read",
            "sop:read",
            "workorder:write",
            "workorder:approve",
            "machine:setpoint:write",
            "machine:lockout",
        }
    ),
}


class PermissionDenied(ToolError):  # noqa: N818 - name fixed by CLAUDE.md Rule 2
    """RBAC denial. Subclasses ToolError so the reason reaches the MCP client unmasked."""


class Principal(BaseModel):
    """A verified caller. Only ever built from a verified token, never from tool arguments."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    subject: str = Field(min_length=1, max_length=256)
    scopes: frozenset[Scope]


PrincipalResolver = Callable[[], Principal | None]

_CURRENT_PRINCIPAL: ContextVar[Principal | None] = ContextVar(
    "factorymind_current_principal", default=None
)


def current_principal() -> Principal:
    """The principal authorised for the tool call in progress. Only valid inside a guard."""
    principal = _CURRENT_PRINCIPAL.get()
    if principal is None:
        raise PermissionDenied("no authorised principal in context")
    return principal


def principal_from_access_token(
    token: AccessToken | None, *, now: datetime | None = None
) -> Principal | None:
    """Map a verified MCP access token to a Principal.

    Unknown scopes (including wildcards such as ``*``) are dropped; expired tokens yield None.
    """
    if token is None:
        return None
    moment = now or datetime.now(UTC)
    if token.expires_at is not None and token.expires_at <= int(moment.timestamp()):
        return None
    subject = token.subject or token.client_id
    if not subject:
        return None
    scopes: frozenset[Scope] = frozenset(s for s in token.scopes if _is_scope(s))
    return Principal(subject=subject, scopes=scopes)


def _is_scope(value: str) -> TypeGuard[Scope]:
    return value in KNOWN_SCOPES


def principal_from_request() -> Principal | None:
    """Default resolver: the token FastMCP's auth provider verified for this request."""
    return principal_from_access_token(get_access_token())


def _trace_id() -> str | None:
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else None


def _jsonable(value: object) -> object:
    # Pydantic dump in JSON mode masks SecretStr, so secrets never reach the hash input.
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return value


P = ParamSpec("P")
R = TypeVar("R")


def requires_scopes(
    *scopes: Scope,
    resolver: PrincipalResolver,
    audit: AuditSink,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Coroutine[Any, Any, R]]]:
    """Guard an async mutating tool: verify principal + scopes on every call, audit, then run.

    The audit write happens before the tool body; if auditing fails the tool does not run.
    """
    if not scopes:
        raise ValueError("requires_scopes needs at least one scope")
    unknown = set(scopes) - KNOWN_SCOPES
    if unknown:
        raise ValueError(f"unknown scopes: {sorted(unknown)}")
    required = frozenset(scopes)

    def decorator(fn: Callable[P, Awaitable[R]]) -> Callable[P, Coroutine[Any, Any, R]]:
        tool_name = fn.__name__

        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                principal = resolver()  # fresh on every call; never cached
            except Exception:
                principal = None
            held = principal.scopes if principal else frozenset()
            missing = required - held
            if principal is None:
                reason = "no verified principal"
            elif missing:
                reason = f"missing scopes: {', '.join(sorted(missing))}"
            else:
                reason = "scopes satisfied"
            allowed = principal is not None and not missing

            span = trace.get_current_span()
            span.set_attribute("rbac.tool", tool_name)
            span.set_attribute("rbac.decision", "allow" if allowed else "deny")

            audit.record(
                AuditEvent(
                    occurred_at=clock(),
                    principal_subject=principal.subject if principal else None,
                    tool=tool_name,
                    scopes_required=tuple(sorted(required)),
                    scopes_held=tuple(sorted(held)),
                    args_sha256=args_sha256(
                        {k: _jsonable(v) for k, v in kwargs.items()}
                        | {"_positional": [_jsonable(a) for a in args]}
                    ),
                    decision="allow" if allowed else "deny",
                    reason=reason,
                    trace_id=_trace_id(),
                )
            )
            if not allowed:
                raise PermissionDenied(f"permission denied for {tool_name}: {reason}")

            token = _CURRENT_PRINCIPAL.set(principal)
            try:
                return await fn(*args, **kwargs)
            finally:
                _CURRENT_PRINCIPAL.reset(token)

        setattr(wrapper, "__required_scopes__", required)  # noqa: B010 - introspection marker
        return wrapper

    return decorator
