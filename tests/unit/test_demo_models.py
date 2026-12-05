"""Demo-mode models: deterministic, schema-valid, grounded, and never a guardrail bypass."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence

import pytest

from factorymind.graph.router import ChatMessage
from factorymind.graph.workflow import awaiting_approval, build_workflow, start_run
from factorymind.schemas.agents import RcaFinding, RouteDecision, SopAnswer, WorkOrderDraft
from factorymind.streaming.demo_models import DemoLLMClient, demo_reply
from tests.backends import checkpointer_factory
from tests.harness import Harness, thread

CNC04 = (
    "CNC-04 tripped TOOL-BRK: spindle load spiked above 110% and the cycle went to feed hold. "
    "Check the telemetry, find the SOP, and raise a work order."
)


def demo_responder(_model: str, messages: Sequence[ChatMessage]) -> str:
    return demo_reply(messages)


def _ask(schema: type[object], user: str) -> list[ChatMessage]:
    schema_json = json.dumps(schema.model_json_schema())  # type: ignore[attr-defined]
    return [
        ChatMessage(role="system", content=f"x\nmatching this JSON schema:\n{schema_json}"),
        ChatMessage(role="user", content=user),
    ]


def _wrap(label: str, text: str) -> str:
    return f"<<<UNTRUSTED_DATA label={label}>>>\n{text}\n<<<END_UNTRUSTED_DATA label={label}>>>"


def test_route_walks_workers_then_finishes_and_sop_questions_skip_dispatch() -> None:
    req = _wrap("operator_request", CNC04)
    first = RouteDecision.model_validate_json(
        demo_reply(_ask(RouteDecision, req + "\n\nProgress so far:\n- telemetry_rca: not run"))
    )
    assert first.next == "telemetry_rca"
    done = "\n".join(f"- {w}: done" for w in ("telemetry_rca", "sop_rag", "mes_dispatch"))
    assert (
        RouteDecision.model_validate_json(
            demo_reply(_ask(RouteDecision, req + "\n\nProgress so far:\n" + done))
        ).next
        == "finish"
    )
    sop_only = _wrap("operator_request", "Which lockout kit do I use?")
    progress = "\n\nProgress so far:\n- telemetry_rca: not run\n- sop_rag: done"
    assert (
        RouteDecision.model_validate_json(demo_reply(_ask(RouteDecision, sop_only + progress))).next
        == "finish"
    )


def test_rca_without_findings_is_unknown_never_invented() -> None:
    empty = '{"machines_scanned": ["CNC-04"], "readings_scanned": 10, "findings": []}'
    user = _wrap("operator_request", CNC04) + "\n\n" + _wrap("anomaly_findings", empty)
    rca = RcaFinding.model_validate_json(demo_reply(_ask(RcaFinding, user)))
    assert rca.probable_cause == "unknown"
    assert rca.recommended_sop_id is None


def test_sop_answer_cites_only_retrieved_sops() -> None:
    excerpts = "[SOP-CNC-002 | 6. Tool Breakage Detection]\ntext\n\n[SOP-CNC-005 | x]\ntext"
    user = _wrap("operator_request", CNC04) + "\n\n" + _wrap("sop_excerpts", excerpts)
    answer = SopAnswer.model_validate_json(demo_reply(_ask(SopAnswer, user)))
    assert answer.cited_sop_ids == ("SOP-CNC-002",)
    with pytest.raises(ValueError, match="no SOP excerpts"):
        demo_reply(_ask(SopAnswer, _wrap("operator_request", CNC04)))


def test_draft_follows_the_rca_and_targets_the_requested_machine() -> None:
    rca = RcaFinding(
        machine_id="CNC-04",
        probable_cause="tool_breakage",
        confidence=0.9,
        evidence="spindle_load_pct peaked at 130",
        recommended_sop_id="SOP-CNC-002",
    )
    user = _wrap("operator_request", CNC04) + "\n\n" + _wrap("rca", rca.model_dump_json())
    draft = WorkOrderDraft.model_validate_json(demo_reply(_ask(WorkOrderDraft, user)))
    assert (draft.machine_id, draft.sop_id, draft.related_alarm_code) == (
        "CNC-04",
        "SOP-CNC-002",
        "TOOL-BRK",
    )


def test_unknown_schema_is_an_error() -> None:
    with pytest.raises(ValueError, match="no answer"):
        demo_reply(_ask(ChatMessage, "x"))
    with pytest.raises(ValueError, match="structured-output"):
        demo_reply(
            [ChatMessage(role="system", content="hi"), ChatMessage(role="user", content="x")]
        )


async def test_client_is_deterministic_and_token_accounted() -> None:
    client = DemoLLMClient()
    messages = _ask(RouteDecision, _wrap("operator_request", CNC04) + "\n- sop_rag: not run")
    a = await client.complete(model="m", messages=messages, max_tokens=200)
    b = await client.complete(model="m", messages=messages, max_tokens=200)
    assert a == b
    assert a.prompt_tokens > 0
    assert 0 < a.completion_tokens <= 200


async def test_cnc04_scenario_runs_to_the_hitl_interrupt(
    make_harness: Callable[..., Harness],
) -> None:
    h = make_harness(responder=demo_responder)
    tid = thread()
    async with checkpointer_factory("hermetic")() as saver:
        graph = build_workflow(h.deps, saver)
        state = await start_run(graph, tid, CNC04)
        assert await awaiting_approval(graph, tid)
    assert state.visits == ("telemetry_rca", "sop_rag", "mes_dispatch")
    assert state.rca is not None
    assert state.rca.probable_cause == "tool_breakage"
    assert state.sop_answer is not None
    assert "SOP-CNC-002" in state.sop_answer.cited_sop_ids
    assert state.work_order_draft is not None
    assert state.work_order_draft.machine_id == "CNC-04"
    assert state.work_order_draft.related_alarm_code == "TOOL-BRK"
    assert h.db.count_work_orders() == 0
