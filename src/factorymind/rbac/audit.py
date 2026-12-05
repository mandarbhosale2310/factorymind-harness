"""Typed audit events and sinks for RBAC decisions."""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from typing import Literal, Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

Decision = Literal["allow", "deny"]


class AuditEvent(BaseModel):
    """One RBAC decision for one tool call. Never carries raw secrets, only an args hash."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: uuid.UUID = Field(default_factory=uuid.uuid4)
    occurred_at: AwareDatetime
    principal_subject: str | None
    tool: str = Field(min_length=1)
    scopes_required: tuple[str, ...]
    scopes_held: tuple[str, ...]
    args_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    decision: Decision
    reason: str = Field(min_length=1, max_length=500)
    trace_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")


class AuditSink(Protocol):
    """Destination for audit events. Implementations must persist synchronously."""

    def record(self, event: AuditEvent) -> None: ...


class InMemoryAuditSink:
    """Thread-safe in-process sink, for tests and local development."""

    def __init__(self) -> None:
        self._events: list[AuditEvent] = []
        self._lock = threading.Lock()

    def record(self, event: AuditEvent) -> None:
        with self._lock:
            self._events.append(event)

    @property
    def events(self) -> tuple[AuditEvent, ...]:
        with self._lock:
            return tuple(self._events)


def args_sha256(payload: object) -> str:
    """Stable SHA-256 of JSON-serialisable tool arguments (secrets must be masked first)."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
