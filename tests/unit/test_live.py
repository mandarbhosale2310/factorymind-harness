"""Live span tap and span -> UI event mapping: per-trace routing, safe attributes, new roots."""

from __future__ import annotations

import asyncio

from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from factorymind.graph.state import AgentState
from factorymind.observability import llm_span, run_span, tool_span
from factorymind.observability.live import SpanRecord, live_span_tap
from factorymind.schemas.agents import RcaFinding
from factorymind.streaming.dual_channel_ws import (
    LlmCall,
    RagSearch,
    ToolCall,
    agent_output,
    events_for_span,
)

_tracer = trace.get_tracer("tests.live")


def record(name: str, kind: str, **attributes: str | int | float | bool) -> SpanRecord:
    return SpanRecord(
        trace_id="0" * 31 + "1",
        span_id="0" * 15 + "1",
        name=name,
        kind=kind,
        start_ns=1_000_000,
        end_ns=3_500_000,
        status="unset",
        attributes=attributes,
    )


async def test_tap_routes_only_the_subscribed_trace_with_safe_attributes() -> None:
    tap = live_span_tap()
    sub = tap.subscribe()
    try:
        with run_span("run", "thread-1"):
            sub.bind(trace.get_current_span().get_span_context().trace_id)
            with llm_span(task="route", tier="light", model="m", agent="supervisor") as usage:
                usage.prompt_tokens = 10
                trace.get_current_span().set_attribute("llm.prompt", "secret prompt")
        with run_span("run", "thread-2"), tool_span(tool="other", server="s"):
            pass  # a different run: never delivered to this subscriber
    finally:
        sub.close()
    names = [r.name for r in sub.records]
    assert names == ["llm.route", "harness.run"]
    llm = sub.records[0]
    assert llm.attributes["llm.tier"] == "light"
    assert "llm.prompt" not in llm.attributes  # not on the allowlist
    assert [r.name for r in sub.drain()] == names
    assert sub.drain() == []


async def test_spans_ended_in_worker_threads_reach_the_loop() -> None:
    tap = live_span_tap()
    sub = tap.subscribe()

    def search() -> None:
        with _tracer.start_as_current_span("retrieval.search") as span:
            span.set_attribute("retrieval.hits", 5)

    try:
        with run_span("run", "thread-3"):
            sub.bind(trace.get_current_span().get_span_context().trace_id)
            await asyncio.to_thread(search)
            await asyncio.sleep(0)  # let the thread-safe callback run
    finally:
        sub.close()
    assert sub.records[0].name == "retrieval.search"


def test_run_span_starts_a_new_trace_linked_to_the_surrounding_span(
    spans: InMemorySpanExporter,
) -> None:
    with _tracer.start_as_current_span("websocket") as outer, run_span("run", "t"):
        pass
    finished = {s.name: s for s in spans.get_finished_spans()}
    run = finished["harness.run"]
    assert run.parent is None
    assert run.context.trace_id != outer.get_span_context().trace_id
    assert [link.context.span_id for link in run.links] == [outer.get_span_context().span_id]


def test_span_records_map_to_live_events() -> None:
    (llm,) = events_for_span(
        "t1",
        record(
            "llm.rca",
            "LLM",
            agent="telemetry_rca",
            **{"llm.task": "rca", "llm.tier": "frontier", "llm.model_name": "big"},
        ),
    )
    assert isinstance(llm, LlmCall)
    assert (llm.tier, llm.model, llm.latency_ms) == ("frontier", "big", 2.5)
    (tool,) = events_for_span(
        "t1",
        record(
            "mcp.client.detect_anomalies",
            "TOOL",
            **{"tool.name": "detect_anomalies", "tool.outcome": "ToolError"},
        ),
    )
    assert isinstance(tool, ToolCall)
    assert tool.outcome == "ToolError"
    (rag,) = events_for_span("t1", record("retrieval.search", "INTERNAL", **{"retrieval.hits": 4}))
    assert isinstance(rag, RagSearch)
    assert rag.hits == 4
    assert events_for_span("t1", record("graph.node.supervisor", "CHAIN")) == []
    assert events_for_span("t1", record("mcp.tool.detect_anomalies", "TOOL")) == []


def test_agent_output_speaks_plainly_and_never_invents_a_cause() -> None:
    unknown = AgentState(
        raw_input="x",
        rca=RcaFinding(
            machine_id="CNC-01", probable_cause="unknown", confidence=0.2, evidence="nothing"
        ),
    )
    out = agent_output("t1", "telemetry_rca", frozenset({"rca"}), unknown)
    assert out is not None
    assert out.headline.startswith("No fault found")
    blocked = AgentState(raw_input="x", terminated="prompt_injection", error="rule hit")
    guard = agent_output("t1", "input_guard", frozenset({"terminated"}), blocked)
    assert guard is not None
    assert guard.headline.startswith("Request blocked")
    stopped = AgentState(raw_input="x", terminated="handoff_limit")
    assert agent_output("t1", "supervisor", frozenset({"terminated"}), stopped) is None
    breaker = agent_output("t1", "circuit_breaker", frozenset(), stopped)
    assert breaker is not None
    assert "handoff limit" in breaker.headline
