"""Workflow tracing: one trace per run/resume with node, LLM and MCP tool spans."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from factorymind.graph.workflow import approve_and_resume, build_workflow, start_run
from factorymind.observability import otel_setup as o
from tests.backends import checkpointer_factory
from tests.harness import REQUEST, Harness, approval, thread


def _attrs(span: ReadableSpan) -> dict[str, object]:
    return dict(span.attributes or {})


async def test_run_and_resume_are_each_one_trace(
    make_harness: Callable[..., Harness], spans: InMemorySpanExporter
) -> None:
    h = make_harness()
    tid = thread()
    token = approval()
    async with checkpointer_factory("hermetic")() as saver:
        graph = build_workflow(h.deps, saver)
        paused = await start_run(graph, tid, REQUEST)
        run_spans = list(spans.get_finished_spans())
        spans.clear()
        final = await approve_and_resume(graph, tid, token)
        resume_spans = list(spans.get_finished_spans())

    # ---- run: a single trace rooted at harness.run
    assert len({s.context.trace_id for s in run_spans}) == 1
    roots = [s for s in run_spans if s.parent is None]
    assert [r.name for r in roots] == ["harness.run"]
    root = _attrs(roots[0])
    assert root[o.RUN_HANDOFF_COUNT] == paused.handoff_count == 3
    assert root[o.RUN_VISITS] == ("telemetry_rca", "sop_rag", "mes_dispatch")
    assert root[o.RUN_TOKENS_TOTAL] == paused.token_usage.total() > 0
    assert root[o.RUN_TERMINATED] == ""  # paused at the HITL interrupt, not terminated

    names = Counter(s.name for s in run_spans)
    assert names["graph.node.supervisor"] == 3
    for worker in ("telemetry_rca", "sop_rag", "mes_dispatch"):
        assert names[f"graph.node.{worker}"] == 1
    assert names["graph.node.mes_commit"] == 0  # interrupt_before: not executed
    assert names["llm.route"] == 3
    assert names["mcp.client.detect_anomalies"] == 1

    by_name = {s.name: s for s in run_spans}
    tool = _attrs(by_name["mcp.client.detect_anomalies"])
    assert tool[o.SPAN_KIND] == "TOOL"
    assert tool[o.TOOL_SERVER] == "telemetry"
    assert tool[o.MACHINE_ID] == "CNC-02"
    assert tool[o.TOOL_OUTCOME] == "ok"
    assert float(str(tool[o.LATENCY_MS])) >= 0
    rca = _attrs(by_name["graph.node.telemetry_rca"])
    assert rca[o.SPAN_KIND] == "AGENT"
    assert rca[o.TOOL_ATTEMPTS] == 1
    llm = _attrs(by_name["llm.rca"])
    assert llm[o.LLM_TOKENS_TOTAL] == 70

    handoffs = [e for s in run_spans if s.name == "graph.node.supervisor" for e in s.events]
    assert [dict(e.attributes or {})["handoff_number"] for e in handoffs] == [1, 2, 3]

    # ---- resume: a separate trace rooted at harness.resume, commit allowed
    assert final.terminated == "completed"
    assert len({s.context.trace_id for s in resume_spans}) == 1
    resume_root = next(s for s in resume_spans if s.parent is None)
    assert resume_root.name == "harness.resume"
    assert _attrs(resume_root)[o.RUN_TERMINATED] == "completed"
    commit = next(s for s in resume_spans if s.name == "graph.node.mes_commit")
    assert _attrs(commit)[o.RBAC_DECISION] == "allow"
    assert any(s.name == "mcp.client.create_maintenance_work_order" for s in resume_spans)

    # ---- nothing sensitive is ever recorded
    secret = token.get_secret_value()
    for s in run_spans + resume_spans:
        dumped = str(_attrs(s)) + str([dict(e.attributes or {}) for e in s.events])
        assert secret not in dumped
        assert "BRG-7208-C3" not in dumped  # request text / prompts are not span data
