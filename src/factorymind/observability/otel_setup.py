"""OpenTelemetry setup and span helpers, exported to a local Arize Phoenix.

One harness run is one trace::

    harness.run / harness.resume              (CHAIN)  handoffs, visits, tokens, outcome
      graph.node.<node>                       (AGENT/CHAIN) machine_id, handoff_count
        llm.<task>                            (LLM)    model, tier, token counts, latency
        mcp.client.<tool>                     (TOOL)   server, attempts, outcome, latency
          mcp.tool.<tool>                     (server side, in-process transports)

Attribute names follow the OpenInference conventions Phoenix renders natively
(``openinference.span.kind``, ``llm.model_name``, ``llm.token_count.*``, ``tool.name``).

Only metadata is recorded: never prompts, model output, tool arguments, or approval tokens.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Final, Literal

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
)
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

SpanKind = Literal["CHAIN", "AGENT", "LLM", "TOOL"]

# --- OpenInference semantic conventions (rendered by Phoenix) --------------------------------
SPAN_KIND: Final = "openinference.span.kind"
PROJECT_NAME: Final = "openinference.project.name"
LLM_MODEL_NAME: Final = "llm.model_name"
LLM_TOKENS_PROMPT: Final = "llm.token_count.prompt"
LLM_TOKENS_COMPLETION: Final = "llm.token_count.completion"
LLM_TOKENS_TOTAL: Final = "llm.token_count.total"
TOOL_NAME: Final = "tool.name"

# --- harness attributes ------------------------------------------------------------------------
MACHINE_ID: Final = "machine_id"
GRAPH_NODE: Final = "graph.node"
GRAPH_HANDOFF_COUNT: Final = "graph.handoff_count"
LATENCY_MS: Final = "latency_ms"
TOOL_SERVER: Final = "tool.server"
TOOL_ATTEMPTS: Final = "tool.attempts"
TOOL_OUTCOME: Final = "tool.outcome"
RBAC_DECISION: Final = "rbac.decision"
RUN_THREAD_ID: Final = "harness.thread_id"
RUN_HANDOFF_COUNT: Final = "harness.handoff_count"
RUN_VISITS: Final = "harness.visits"
RUN_TOKENS_TOTAL: Final = "harness.tokens.total"
RUN_TERMINATED: Final = "harness.terminated"
RUN_DEGRADED: Final = "harness.degraded"

_tracer = trace.get_tracer("factorymind.observability")


class TracingSettings(BaseSettings):
    """Standard OTel / Phoenix environment variables (no prefix: shared with other tools)."""

    # extra="ignore": the shared .env holds other services' variables too.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True)

    otel_exporter_otlp_endpoint: str = "http://localhost:4317"  # Phoenix OTLP gRPC
    otel_service_name: str = "factorymind-harness"
    phoenix_project_name: str = "factorymind"
    # Required when Phoenix runs with authentication (the default in recent images).
    phoenix_api_key: SecretStr | None = None
    factorymind_tracing_enabled: bool = True


def otlp_headers(settings: TracingSettings) -> tuple[tuple[str, str], ...]:
    """gRPC metadata for the OTLP exporter (the API key never appears in spans or logs)."""
    if settings.phoenix_api_key is None:
        return ()
    return (("authorization", f"Bearer {settings.phoenix_api_key.get_secret_value()}"),)


_lock = threading.Lock()
_provider: TracerProvider | None = None


def configure_tracing(
    settings: TracingSettings | None = None, exporter: SpanExporter | None = None
) -> TracerProvider:
    """Install the global tracer provider once; later calls reuse it.

    Without ``exporter`` spans go to Phoenix over OTLP gRPC in batches. An injected exporter
    (tests, smoke checks) is attached with a synchronous processor, also to an existing provider.
    """
    global _provider
    settings = settings or TracingSettings()
    with _lock:
        if _provider is None:
            resource = Resource.create(
                {
                    "service.name": settings.otel_service_name,
                    PROJECT_NAME: settings.phoenix_project_name,
                }
            )
            provider = TracerProvider(resource=resource)
            if exporter is None and settings.factorymind_tracing_enabled:
                from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                    OTLPSpanExporter,
                )

                provider.add_span_processor(
                    BatchSpanProcessor(
                        OTLPSpanExporter(
                            endpoint=settings.otel_exporter_otlp_endpoint,
                            insecure=True,
                            headers=otlp_headers(settings),
                        )
                    )
                )
            trace.set_tracer_provider(provider)
            _provider = provider
            if exporter is not None:
                provider.add_span_processor(SimpleSpanProcessor(exporter))
        elif exporter is not None:
            _provider.add_span_processor(SimpleSpanProcessor(exporter))
        return _provider


def shutdown_tracing() -> None:
    """Flush pending spans (call before process exit)."""
    with _lock:
        if _provider is not None:
            _provider.force_flush()
            _provider.shutdown()


# ------------------------------------------------------------------------------- span helpers


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 3)


@dataclass(slots=True)
class RunOutcome:
    """What a run span records at exit. Filled in by the caller before the block ends.

    Mutable by design (not a Pydantic boundary model): it is a local accumulator that
    never crosses a module boundary as data.
    """

    handoff_count: int = 0
    visits: Sequence[str] = field(default_factory=tuple)
    tokens_total: int = 0
    terminated: str | None = None
    degraded: Sequence[str] = field(default_factory=tuple)


@contextmanager
def run_span(kind: Literal["run", "resume", "reject"], thread_id: str) -> Iterator[RunOutcome]:
    """Root span for one run or resume; every node, LLM and tool span nests under it.

    Always a new trace, even inside another span (e.g. FastAPI's own span for a WebSocket that
    carries many runs): one run is one trace. The surrounding span, if any, is kept as a link.
    """
    outcome = RunOutcome()
    surrounding = trace.get_current_span().get_span_context()
    links = [trace.Link(surrounding)] if surrounding.is_valid else []
    with _tracer.start_as_current_span(
        f"harness.{kind}", context=otel_context.Context(), links=links
    ) as span:
        span.set_attribute(SPAN_KIND, "CHAIN")
        span.set_attribute(RUN_THREAD_ID, thread_id)
        start = time.perf_counter()
        try:
            yield outcome
        finally:
            span.set_attribute(RUN_HANDOFF_COUNT, outcome.handoff_count)
            span.set_attribute(RUN_VISITS, list(outcome.visits))
            span.set_attribute(RUN_TOKENS_TOTAL, outcome.tokens_total)
            span.set_attribute(RUN_TERMINATED, outcome.terminated or "")
            span.set_attribute(RUN_DEGRADED, list(outcome.degraded))
            span.set_attribute(LATENCY_MS, _elapsed_ms(start))


@contextmanager
def node_span(
    node: str, *, kind: SpanKind, machine_id: str | None, handoff_count: int
) -> Iterator[trace.Span]:
    """One LangGraph node execution."""
    with _tracer.start_as_current_span(f"graph.node.{node}") as span:
        span.set_attribute(SPAN_KIND, kind)
        span.set_attribute(GRAPH_NODE, node)
        span.set_attribute(MACHINE_ID, machine_id or "")
        span.set_attribute(GRAPH_HANDOFF_COUNT, handoff_count)
        start = time.perf_counter()
        try:
            yield span
        finally:
            span.set_attribute(LATENCY_MS, _elapsed_ms(start))


@dataclass(slots=True)
class LlmUsage:
    """Token counts reported back into an LLM span (local accumulator, see ``RunOutcome``)."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str | None = None


@contextmanager
def llm_span(*, task: str, tier: str, model: str, agent: str) -> Iterator[LlmUsage]:
    """One routed model call (litellm in production, a scripted client in tests)."""
    usage = LlmUsage()
    with _tracer.start_as_current_span(f"llm.{task}") as span:
        span.set_attribute(SPAN_KIND, "LLM")
        span.set_attribute(LLM_MODEL_NAME, model)
        span.set_attribute("llm.task", task)
        span.set_attribute("llm.tier", tier)
        span.set_attribute("agent", agent)
        start = time.perf_counter()
        try:
            yield usage
        finally:
            if usage.model:
                span.set_attribute(LLM_MODEL_NAME, usage.model)
            span.set_attribute(LLM_TOKENS_PROMPT, usage.prompt_tokens)
            span.set_attribute(LLM_TOKENS_COMPLETION, usage.completion_tokens)
            span.set_attribute(LLM_TOKENS_TOTAL, usage.prompt_tokens + usage.completion_tokens)
            span.set_attribute(LATENCY_MS, _elapsed_ms(start))


@contextmanager
def tool_span(*, tool: str, server: str, machine_id: str | None = None) -> Iterator[trace.Span]:
    """Client side of one MCP tool call. Exceptions mark the outcome and propagate."""
    with _tracer.start_as_current_span(f"mcp.client.{tool}") as span:
        span.set_attribute(SPAN_KIND, "TOOL")
        span.set_attribute(TOOL_NAME, tool)
        span.set_attribute(TOOL_SERVER, server)
        if machine_id is not None:
            span.set_attribute(MACHINE_ID, machine_id)
        start = time.perf_counter()
        try:
            yield span
        except BaseException as exc:
            span.set_attribute(TOOL_OUTCOME, type(exc).__name__)
            raise
        else:
            span.set_attribute(TOOL_OUTCOME, "ok")
        finally:
            span.set_attribute(LATENCY_MS, _elapsed_ms(start))
