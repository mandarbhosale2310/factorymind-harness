"""Zero-trust RBAC for agent-callable MCP tools (CLAUDE.md Rule 2).

- Deny by default: no principal, unknown principal or missing scope -> ``PermissionDenied``.
- The principal is resolved from the verified request context on *every* call (never from
  tool arguments, never cached).
- Every decision (allow and deny) is written to an ``AuditSink`` as a typed ``AuditEvent``.
"""

from factorymind.rbac.approval import (
    APPROVAL_TOKEN_VERSION,
    ApprovalAction,
    ApprovalClaims,
    ApprovalTokenError,
    issue_approval_token,
    verify_approval_token,
)
from factorymind.rbac.audit import AuditEvent, AuditSink, InMemoryAuditSink, args_sha256
from factorymind.rbac.core import (
    ROLE_SCOPES,
    PermissionDenied,
    Principal,
    PrincipalResolver,
    Role,
    Scope,
    current_principal,
    principal_from_access_token,
    principal_from_request,
    requires_scopes,
)

__all__ = [
    "APPROVAL_TOKEN_VERSION",
    "ROLE_SCOPES",
    "ApprovalAction",
    "ApprovalClaims",
    "ApprovalTokenError",
    "AuditEvent",
    "AuditSink",
    "InMemoryAuditSink",
    "PermissionDenied",
    "Principal",
    "PrincipalResolver",
    "Role",
    "Scope",
    "args_sha256",
    "current_principal",
    "issue_approval_token",
    "principal_from_access_token",
    "principal_from_request",
    "requires_scopes",
    "verify_approval_token",
]
