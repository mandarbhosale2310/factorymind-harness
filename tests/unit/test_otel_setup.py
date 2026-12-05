"""Span helpers: kinds, OpenInference attributes, nesting, latency, error outcome."""

from __future__ import annotations

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from factorymind.observability import (
    TracingSettings,
    configure_tracing,
    llm_span,
    node_span,
    run_span,
    tool_span,
)
from factorymind.observability import otel_setup as o


def test_configure_is_idempotent_and_sets_resource() -> None:
    first = configure_tracing(TracingSettings(factorymind_tracing_enabled=False))
    second = configure_tracing()
    assert first is second
    assert first.resource.attributes["service.name"] == "factorymind-harness"
    assert first.resource.attributes[o.PROJECT_NAME] == "factorymind"


def test_settings_read_standard_otel_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://phoenix:4317")
    monkeypatch.setenv("OTEL_SERVICE_NAME", "svc")
    s = TracingSettings()
    assert s.otel_exporter_otlp_endpoint == "http://phoenix:4317"
    assert s.otel_service_name == "svc"


def test_phoenix_api_key_is_sent_as_bearer_header(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PHOENIX_API_KEY", raising=False)
    assert o.otlp_headers(TracingSettings(_env_file=None)) == ()  # type: ignore[call-arg]
    monkeypatch.setenv("PHOENIX_API_KEY", "px-secret")
    s = TracingSettings()
    assert o.otlp_headers(s) == (("authorization", "Bearer px-secret"),)
    assert "px-secret" not in repr(s)  # SecretStr: never printed


def test_nested_spans_share_one_trace(spans: InMemorySpanExporter) -> None:
    with run_span("run", "t-1") as outcome:
        with node_span("telemetry_rca", kind="AGENT", machine_id="CNC-02", handoff_count=1):
            with llm_span(task="rca", tier="frontier", model="m/big", agent="telemetry_rca") as u:
                u.prompt_tokens, u.completion_tokens = 120, 30
            with tool_span(tool="detect_anomalies", server="telemetry", machine_id="CNC-02"):
                pass
        outcome.handoff_count = 1
        outcome.visits = ("telemetry_rca",)
        outcome.tokens_total = 150
        outcome.terminated = "completed"

    got = {s.name: s for s in spans.get_finished_spans()}
    assert set(got) == {
        "harness.run",
        "graph.node.telemetry_rca",
        "llm.rca",
        "mcp.client.detect_anomalies",
    }
    assert len({s.context.trace_id for s in got.values()}) == 1
    root = got["harness.run"]
    assert root.parent is None
    assert got["graph.node.telemetry_rca"].parent.span_id == root.context.span_id  # type: ignore[union-attr]

    attrs = root.attributes or {}
    assert attrs[o.RUN_HANDOFF_COUNT] == 1
    assert attrs[o.RUN_VISITS] == ("telemetry_rca",)
    assert attrs[o.RUN_TOKENS_TOTAL] == 150
    assert attrs[o.RUN_TERMINATED] == "completed"
    assert attrs[o.LATENCY_MS] >= 0  # type: ignore[operator]

    llm = got["llm.rca"].attributes or {}
    assert llm[o.SPAN_KIND] == "LLM"
    assert llm[o.LLM_MODEL_NAME] == "m/big"
    assert (llm[o.LLM_TOKENS_PROMPT], llm[o.LLM_TOKENS_COMPLETION]) == (120, 30)
    assert llm[o.LLM_TOKENS_TOTAL] == 150

    node = got["graph.node.telemetry_rca"].attributes or {}
    assert node[o.SPAN_KIND] == "AGENT"
    assert node[o.MACHINE_ID] == "CNC-02"
    assert node[o.GRAPH_HANDOFF_COUNT] == 1

    tool = got["mcp.client.detect_anomalies"].attributes or {}
    assert tool[o.SPAN_KIND] == "TOOL"
    assert tool[o.TOOL_NAME] == "detect_anomalies"
    assert tool[o.TOOL_OUTCOME] == "ok"


def _failing_tool_call() -> None:
    with tool_span(tool="detect_anomalies", server="telemetry"):
        raise TimeoutError


def _failing_resume() -> None:
    with run_span("resume", "t-2") as outcome:
        outcome.handoff_count = 3
        raise RuntimeError("boom")


def test_tool_span_records_failure_and_reraises(spans: InMemorySpanExporter) -> None:
    with pytest.raises(TimeoutError):
        _failing_tool_call()
    (span,) = spans.get_finished_spans()
    assert (span.attributes or {})[o.TOOL_OUTCOME] == "TimeoutError"


def test_run_span_records_outcome_even_on_error(spans: InMemorySpanExporter) -> None:
    with pytest.raises(RuntimeError):
        _failing_resume()
    (span,) = spans.get_finished_spans()
    assert (span.attributes or {})[o.RUN_HANDOFF_COUNT] == 3
    assert span.name == "harness.resume"
