"""Live span tap: hands a run's finished OTel spans to the process that started the run.

The Command Center streams these to the operator's screen (which model tier answered, which
tool was called, how the RAG search went) and shows the run's own trace when it finishes. The
tap is one more span processor next to the Phoenix exporter, so the UI shows exactly the spans
Phoenix receives, never a re-enactment.

Like every span in the harness, a ``SpanRecord`` carries metadata only, and only attributes on
an explicit allowlist: never prompts, model output, tool arguments or approval tokens.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Sequence
from typing import Final, Literal

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import StatusCode
from pydantic import BaseModel, ConfigDict, Field

from factorymind.observability.otel_setup import TracingSettings, configure_tracing

AttrValue = str | int | float | bool

#: Span attributes that may leave the process with a ``SpanRecord``.
SAFE_ATTRIBUTES: Final[frozenset[str]] = frozenset(
    {
        "openinference.span.kind",
        "llm.model_name",
        "llm.task",
        "llm.tier",
        "llm.token_count.prompt",
        "llm.token_count.completion",
        "llm.token_count.total",
        "agent",
        "tool.name",
        "tool.server",
        "tool.attempts",
        "tool.outcome",
        "rbac.decision",
        "rbac.tool",
        "machine_id",
        "graph.node",
        "graph.next",
        "graph.handoff_count",
        "graph.terminated",
        "guardrail.rule",
        "worker.degraded",
        "telemetry.findings",
        "retrieval.k",
        "retrieval.hits",
        "retrieval.exact_identifiers",
        "latency_ms",
        "harness.thread_id",
        "harness.handoff_count",
        "harness.visits",
        "harness.tokens.total",
        "harness.terminated",
        "harness.degraded",
    }
)


class SpanRecord(BaseModel):
    """One finished span, reduced to safe metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trace_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    span_id: str = Field(pattern=r"^[0-9a-f]{16}$")
    parent_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{16}$")
    name: str
    kind: str
    start_ns: int = Field(ge=0)
    end_ns: int = Field(ge=0)
    status: Literal["ok", "error", "unset"]
    attributes: dict[str, AttrValue]

    @property
    def duration_ms(self) -> float:
        return round((self.end_ns - self.start_ns) / 1e6, 3)


def _safe_attributes(span: ReadableSpan) -> dict[str, AttrValue]:
    out: dict[str, AttrValue] = {}
    for key, value in (span.attributes or {}).items():
        if key not in SAFE_ATTRIBUTES:
            continue
        if isinstance(value, str | int | float | bool):
            out[key] = value
        elif isinstance(value, Sequence):  # e.g. visited workers: one readable string
            out[key] = ", ".join(str(v) for v in value)
    return out


def to_record(span: ReadableSpan) -> SpanRecord | None:
    ctx = span.context
    if ctx is None or span.start_time is None or span.end_time is None:
        return None
    code = span.status.status_code
    return SpanRecord(
        trace_id=format(ctx.trace_id, "032x"),
        span_id=format(ctx.span_id, "016x"),
        parent_id=format(span.parent.span_id, "016x") if span.parent else None,
        name=span.name,
        kind=str((span.attributes or {}).get("openinference.span.kind", "INTERNAL")),
        start_ns=span.start_time,
        end_ns=span.end_time,
        status="error" if code == StatusCode.ERROR else "ok" if code == StatusCode.OK else "unset",
        attributes=_safe_attributes(span),
    )


class TraceSubscription:
    """Collects one trace's spans; ``live`` delivers each on the subscriber's event loop."""

    def __init__(self, tap: LiveSpanTap) -> None:
        self._tap = tap
        self._loop = asyncio.get_running_loop()
        self._loop_thread = threading.get_ident()
        self.trace_id: int | None = None
        self.live: asyncio.Queue[SpanRecord] = asyncio.Queue()
        self.records: list[SpanRecord] = []

    def bind(self, trace_id: int) -> None:
        if trace_id == 0:  # no tracer provider installed: nothing will ever arrive
            return
        self.trace_id = trace_id
        self._tap._attach(trace_id, self)

    def deliver(self, record: SpanRecord) -> None:
        if threading.get_ident() == self._loop_thread:
            self._receive(record)  # same thread: keep the exact span-end order
        else:  # spans ended in worker threads (e.g. the RAG search) hop onto the loop
            self._loop.call_soon_threadsafe(self._receive, record)

    def _receive(self, record: SpanRecord) -> None:
        self.records.append(record)
        self.live.put_nowait(record)

    def drain(self) -> list[SpanRecord]:
        out: list[SpanRecord] = []
        while not self.live.empty():
            out.append(self.live.get_nowait())
        return out

    def close(self) -> None:
        if self.trace_id is not None:
            self._tap._detach(self.trace_id, self)


class LiveSpanTap(SpanExporter):
    """Span exporter that routes finished spans to per-trace subscribers. Drops the rest."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subs: dict[int, TraceSubscription] = {}

    def subscribe(self) -> TraceSubscription:
        return TraceSubscription(self)

    def _attach(self, trace_id: int, sub: TraceSubscription) -> None:
        with self._lock:
            self._subs[trace_id] = sub

    def _detach(self, trace_id: int, sub: TraceSubscription) -> None:
        with self._lock:
            if self._subs.get(trace_id) is sub:
                del self._subs[trace_id]

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        for span in spans:
            if span.context is None:
                continue
            with self._lock:
                sub = self._subs.get(span.context.trace_id)
            if sub is None:
                continue
            record = to_record(span)
            if record is not None:
                sub.deliver(record)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        with self._lock:
            self._subs.clear()


_TAP: LiveSpanTap | None = None
_TAP_LOCK = threading.Lock()


def live_span_tap(settings: TracingSettings | None = None) -> LiveSpanTap:
    """The process-wide tap, attached to the global tracer provider on first use.

    ``settings`` is used only if no provider exists yet (see ``configure_tracing``).
    """
    global _TAP
    with _TAP_LOCK:
        if _TAP is None:
            tap = LiveSpanTap()
            configure_tracing(settings, exporter=tap)
            _TAP = tap
        return _TAP
