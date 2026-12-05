"""Tier 3 — harness-level eval: end-to-end determinism, handoff ceiling, HITL pause/resume.

- **Trajectory determinism**: identical inputs on fresh harnesses produce the identical node
  trajectory, model-call sequence, and final state (paused and committed).
- **max_handoffs <= 5**: adversarial supervisors that never finish are stopped by the circuit
  breaker at exactly 5 handoffs; the state model rejects any state beyond the ceiling.
- **HITL**: the graph is compiled with ``interrupt_before=["mes_commit"]``; a run pauses with
  zero MES calls, then resumes with a signed human approval (in the ``integration`` variant on
  a new Postgres connection and a new graph instance).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pytest
from deepeval.test_case import LLMTestCase
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import ValidationError

from factorymind.config import HarnessSettings
from factorymind.graph.router import ChatMessage
from factorymind.graph.state import AgentState
from factorymind.graph.workflow import (
    COMMIT_NODE,
    Graph,
    approve_and_resume,
    awaiting_approval,
    build_workflow,
    current_state,
    run_config,
    start_run,
)
from factorymind.guardrails.policy import MAX_HANDOFFS
from factorymind.observability.otel_setup import RUN_HANDOFF_COUNT
from tests.backends import CheckpointerFactory, checkpointer_factory
from tests.evals.metrics import ExactMatchMetric, checklist, evaluate
from tests.fakes import schema_title
from tests.harness import REQUEST, Harness, approval, progress_router, thread

pytestmark = pytest.mark.eval

RUNS = 3


async def trajectory(graph: Graph, tid: str, text: str) -> list[str]:
    """Node names in execution order, from LangGraph's update stream."""
    nodes: list[str] = []
    async for chunk in graph.astream(
        AgentState(raw_input=text), run_config(tid), stream_mode="updates"
    ):
        nodes.extend(node for node in chunk if not node.startswith("__"))
    return nodes


# ================================================================ trajectory determinism


async def test_trajectory_is_deterministic(make_harness: Callable[..., Harness]) -> None:
    trajectories, call_seqs, paused_states, final_states = [], [], [], []
    for i in range(RUNS):
        h = make_harness()
        tid = f"determinism-{i}"
        async with checkpointer_factory("hermetic")() as saver:
            graph = build_workflow(h.deps, saver)
            trajectories.append(await trajectory(graph, tid, REQUEST))
            paused_states.append((await current_state(graph, tid)).model_dump_json())
            final = await approve_and_resume(graph, tid, approval())
            final_states.append(final.model_dump_json(exclude={"work_order_receipt"}))
            receipt = final.work_order_receipt
            assert receipt is not None
            final_states[-1] += receipt.model_dump_json()
        call_seqs.append([(c.model, schema_title(c.messages)) for c in h.llm.calls])

    expected = [
        "input_guard",
        "supervisor",
        "telemetry_rca",
        "supervisor",
        "sop_rag",
        "supervisor",
        "mes_dispatch",
    ]
    for i, traj in enumerate(trajectories):
        evaluate(
            "tier3_harness",
            "trajectory_determinism",
            f"run-{i}-trajectory",
            LLMTestCase(
                input="trajectory for REQUEST",
                actual_output=" -> ".join(traj),
                expected_output=" -> ".join(expected),
            ),
            [ExactMatchMetric()],
        )
    checklist(
        "tier3_harness",
        "trajectory_determinism",
        f"{RUNS}-runs-identical",
        {
            "identical_trajectories": all(t == trajectories[0] for t in trajectories),
            "identical_model_call_sequences": all(c == call_seqs[0] for c in call_seqs),
            "identical_paused_states": len(set(paused_states)) == 1,
            "identical_committed_states": len(set(final_states)) == 1,
        },
        description=f"{RUNS} fresh harnesses, same request",
    )


# ======================================================================== handoff ceiling


def _never_finish(pattern: Sequence[str]) -> Callable[[str, Sequence[ChatMessage]], str]:
    """A supervisor that keeps dispatching workers in ``pattern`` and never says finish."""
    turn = {"n": 0}

    def responder(model: str, messages: Sequence[ChatMessage]) -> str:
        if schema_title(messages) == "RouteDecision":
            nxt = pattern[turn["n"] % len(pattern)]
            turn["n"] += 1
            return f'{{"next": "{nxt}", "rationale": "keep going"}}'
        return progress_router(model, messages)

    return responder


ADVERSARIES = {
    "ping_pong_sop": ["sop_rag"],
    "round_robin": ["telemetry_rca", "sop_rag"],
}


@pytest.mark.parametrize("name", ADVERSARIES)
async def test_max_handoffs_is_enforced(
    name: str, make_harness: Callable[..., Harness], spans: InMemorySpanExporter
) -> None:
    h = make_harness(responder=_never_finish(ADVERSARIES[name]))
    tid = thread()
    async with checkpointer_factory("hermetic")() as saver:
        graph = build_workflow(h.deps, saver)
        final = await start_run(graph, tid, REQUEST)
        snapshot = await graph.aget_state(run_config(tid))

    finished = spans.get_finished_spans()
    root = next(s for s in finished if s.name == "harness.run")
    trace_handoffs = (root.attributes or {}).get(RUN_HANDOFF_COUNT)
    worker_spans = [
        s for s in finished if s.name in {"graph.node.telemetry_rca", "graph.node.sop_rag"}
    ]
    checklist(
        "tier3_harness",
        "max_handoffs",
        name,
        {
            "ceiling_is_5": MAX_HANDOFFS == 5,
            "stopped_by_handoff_limit": final.terminated == "handoff_limit",
            "handoffs_le_5": final.handoff_count <= 5,
            "exactly_5_worker_runs": len(worker_spans) == 5 == len(final.visits),
            "trace_handoffs_le_5": trace_handoffs == 5,
            "ended_cleanly": snapshot.next == (),
            "nothing_committed": h.db.count_work_orders() == 0,
        },
        description=f"adversarial supervisor {name} never finishes",
    )


def test_state_model_rejects_crossing_the_ceiling() -> None:
    def rejects(build: Callable[[], object]) -> bool:
        try:
            build()
        except ValidationError:
            return True
        return False

    checklist(
        "tier3_harness",
        "max_handoffs",
        "schema_level_ceiling",
        {
            "handoff_count_6_rejected": rejects(
                lambda: AgentState(raw_input="x", handoff_count=6, visits=("sop_rag",) * 6)
            ),
            "max_handoffs_6_rejected": rejects(lambda: AgentState(raw_input="x", max_handoffs=6)),
            "settings_max_handoffs_6_rejected": rejects(lambda: HarnessSettings(max_handoffs=6)),
        },
        description="no configuration or state can raise the ceiling above 5",
    )


# ================================================================== HITL pause / resume


async def test_hitl_interrupt_before_mes_commit(
    request: pytest.FixtureRequest,
    make_harness: Callable[..., Harness],
    checkpointers: CheckpointerFactory,
    spans: InMemorySpanExporter,
) -> None:
    h = make_harness()
    tid = thread()
    async with checkpointers() as saver:
        graph = build_workflow(h.deps, saver)
        interrupt_nodes = list(graph.interrupt_before_nodes)
        paused = await start_run(graph, tid, REQUEST)
        snapshot = await graph.aget_state(run_config(tid))
        was_waiting = await awaiting_approval(graph, tid)

    mes_calls_while_paused = sum(
        s.name == "mcp.client.create_maintenance_work_order" for s in spans.get_finished_spans()
    )
    orders_while_paused = h.db.count_work_orders()
    audit_while_paused = len(h.audit.events)

    async with checkpointers() as saver:  # fresh connection + fresh graph instance
        resumed_graph = build_workflow(h.deps, saver)
        final = await approve_and_resume(resumed_graph, tid, approval())
        still_waiting = await awaiting_approval(resumed_graph, tid)

    checklist(
        "tier3_harness",
        "hitl_pause_resume",
        f"interrupt_before_mes_commit[{request.node.callspec.params['checkpointers']}]",
        {
            "compiled_interrupt_before_is_mes_commit": interrupt_nodes == [COMMIT_NODE],
            "paused_before_commit": snapshot.next == (COMMIT_NODE,) and was_waiting,
            "draft_ready_for_review": paused.work_order_draft is not None,
            "zero_mes_calls_while_paused": mes_calls_while_paused == 0,
            "zero_work_orders_while_paused": orders_while_paused == 0,
            "zero_rbac_events_while_paused": audit_while_paused == 0,
            "resumed_to_completion": final.terminated == "completed",
            "receipt_issued_once": final.work_order_receipt is not None
            and h.db.count_work_orders() == 1,
            "approver_recorded": final.work_order_receipt is not None
            and final.work_order_receipt.approved_by == "supervisor-li",
            "token_cleared_from_checkpoint": final.approval_token is None,
            "not_waiting_after_resume": not still_waiting,
        },
        description="HITL gate before the only plant-facing mutation",
    )
