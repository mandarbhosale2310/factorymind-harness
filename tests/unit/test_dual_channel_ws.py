"""Dual-channel streaming: priority, shared seq, barge-in, auth, real graph state events."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from starlette.websockets import WebSocketDisconnect

from factorymind.graph.state import AgentState
from factorymind.graph.workflow import build_workflow
from factorymind.guardrails.policy import TokenLedger
from factorymind.rbac import ROLE_SCOPES, InMemoryAuditSink, Principal
from factorymind.schemas.agents import RcaFinding, SopAnswer, TerminationReason, WorkOrderDraft
from factorymind.streaming.dual_channel_ws import (
    BEARER_SUBPROTOCOL,
    ApprovalGate,
    AssistantDelta,
    ConversationEngine,
    DualChannelSession,
    FinalResponse,
    GraphEngine,
    NodeProgress,
    RunFinished,
    StateEvent,
    ToolResult,
    create_app,
    events_for,
    final_response,
)
from mcp_servers.schemas import AnomalyReport, WorkOrderReceipt
from tests.backends import CheckpointerFactory
from tests.harness import REQUEST, Harness

TOKEN = "good-token"  # noqa: S105 - test credential


@dataclass
class FakeEngine:
    """Speech: ``words`` chunks gated by ``speech_gate``; agents: ``steps`` state events."""

    words: int = 5
    steps: int = 3
    speech_gate: asyncio.Event = field(default_factory=asyncio.Event)
    run_gate: asyncio.Event = field(default_factory=asyncio.Event)

    async def speak(self, turn_id: str, text: str) -> AsyncIterator[str]:
        for i in range(self.words):
            if i == 2:
                await self.speech_gate.wait()  # hold mid-sentence so barge-in can land
            yield f"w{i} "

    async def run_agents(self, turn_id: str, text: str) -> AsyncIterator[StateEvent]:
        await self.run_gate.wait()
        for i in range(self.steps):
            yield NodeProgress(turn_id=turn_id, node=f"n{i}", handoff_count=i)
        yield RunFinished(turn_id=turn_id, status="completed")


async def run_session(
    engine: ConversationEngine, script: Callable[[DualChannelSession], object]
) -> list[dict[str, object]]:
    sent: list[str] = []

    async def send(text: str) -> None:
        sent.append(text)

    session = DualChannelSession(engine, send, "s1")
    pump = asyncio.create_task(session.pump())
    result = script(session)
    if asyncio.iscoroutine(result):
        await result
    await session.wait_idle()
    await session.close()
    await pump
    return [json.loads(s) for s in sent]


def utter(turn: str, text: str = "CNC-02 VIB-HI") -> str:
    return json.dumps({"type": "user_utterance", "turn_id": turn, "text": text})


def types(frames: list[dict[str, object]], channel: str) -> list[str]:
    return [f["payload"]["type"] for f in frames if f["channel"] == channel]  # type: ignore[index]


async def test_both_channels_share_a_strictly_increasing_seq() -> None:
    engine = FakeEngine()
    engine.speech_gate.set()
    engine.run_gate.set()

    async def script(s: DualChannelSession) -> None:
        await s.receive(utter("t1"))

    frames = await run_session(engine, script)
    seqs = [f["seq"] for f in frames]
    assert seqs == list(range(1, len(frames) + 1))
    assert types(frames, "conversation") == ["assistant_delta"] * 5 + ["turn_complete"]
    assert types(frames, "state") == ["node_progress"] * 3 + ["run_finished"]
    assert all(f["session_id"] == "s1" for f in frames)


async def test_conversation_frames_outrank_queued_state_frames() -> None:
    sent: list[str] = []
    gate = asyncio.Event()

    async def send(text: str) -> None:
        await gate.wait()
        sent.append(text)

    session = DualChannelSession(FakeEngine(), send, "s1")
    # state queued first, then conversation: conversation must still go out first
    session.publish(NodeProgress(turn_id="t1", node="supervisor", handoff_count=0))
    session.publish(NodeProgress(turn_id="t1", node="sop_rag", handoff_count=1))
    session.publish(AssistantDelta(turn_id="t1", text="hello"))
    pump = asyncio.create_task(session.pump())
    gate.set()
    await session.close()
    await pump
    order = [json.loads(s)["payload"]["type"] for s in sent]
    assert order == ["assistant_delta", "node_progress", "node_progress"]


async def test_barge_in_cancels_speech_but_agents_keep_running() -> None:
    engine = FakeEngine()

    async def script(s: DualChannelSession) -> None:
        await s.receive(utter("t1"))
        await asyncio.sleep(0.01)  # speech is now held mid-sentence at the gate
        await s.receive(json.dumps({"type": "barge_in", "turn_id": "t1"}))
        engine.run_gate.set()  # background run proceeds after the interruption

    frames = await run_session(engine, script)
    convo = [f["payload"] for f in frames if f["channel"] == "conversation"]
    assert [p["type"] for p in convo] == ["assistant_delta", "assistant_delta", "turn_cancelled"]  # type: ignore[index]
    assert convo[-1] == {"type": "turn_cancelled", "turn_id": "t1", "reason": "barge_in"}
    assert "turn_complete" not in types(frames, "conversation")
    assert types(frames, "state") == ["node_progress"] * 3 + ["run_finished"]


async def test_new_utterance_supersedes_current_speech() -> None:
    engine = FakeEngine()

    async def script(s: DualChannelSession) -> None:
        await s.receive(utter("t1"))
        await asyncio.sleep(0.01)
        engine.speech_gate.set()  # t2 will speak through; t1 is cancelled first
        await s.receive(utter("t2"))
        engine.run_gate.set()

    frames = await run_session(engine, script)
    convo = [f["payload"] for f in frames if f["channel"] == "conversation"]
    cancelled = [p for p in convo if p["type"] == "turn_cancelled"]  # type: ignore[index]
    assert cancelled == [{"type": "turn_cancelled", "turn_id": "t1", "reason": "superseded"}]
    assert {"type": "turn_complete", "turn_id": "t2"} in convo
    t1_deltas = [p for p in convo if p["type"] == "assistant_delta" and p["turn_id"] == "t1"]  # type: ignore[index]
    assert len(t1_deltas) <= 2


async def test_malformed_frames_get_a_protocol_error() -> None:
    engine = FakeEngine()

    async def script(s: DualChannelSession) -> None:
        await s.receive("not json")
        await s.receive(json.dumps({"type": "approve_work_order", "turn_id": "t1"}))
        await s.receive(json.dumps({"type": "user_utterance", "turn_id": "bad id!", "text": "x"}))

    frames = await run_session(engine, script)
    assert types(frames, "conversation") == ["protocol_error"] * 3


async def test_engine_failure_is_reported_on_the_state_bus() -> None:
    class Broken(FakeEngine):
        async def run_agents(self, turn_id: str, text: str) -> AsyncIterator[StateEvent]:
            raise RuntimeError("db down")
            yield  # pragma: no cover

    engine = Broken()
    engine.speech_gate.set()

    async def script(s: DualChannelSession) -> None:
        await s.receive(utter("t1"))

    frames = await run_session(engine, script)
    finished = [f["payload"] for f in frames if f["payload"]["type"] == "run_finished"]  # type: ignore[index]
    assert finished == [
        {"type": "run_finished", "turn_id": "t1", "status": "error", "reason": None}
    ]


# ------------------------------------------------------------------------------ websocket


def make_client() -> TestClient:
    def engine_factory(_subject: str, _session: str) -> ConversationEngine:
        e = FakeEngine()
        e.speech_gate.set()
        e.run_gate.set()
        return e

    app = create_app(engine_factory, lambda token: "operator-1" if token == TOKEN else None)
    return TestClient(app)


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong"}, {"Authorization": f"Basic {TOKEN}"}],
)
def test_websocket_denies_without_a_valid_bearer_token(headers: dict[str, str]) -> None:
    with (
        make_client() as client,
        pytest.raises(WebSocketDisconnect) as info,
        client.websocket_connect("/ws/sessions/s1", headers=headers),
    ):
        pass
    assert info.value.code == 1008


def test_websocket_rejects_bad_session_ids() -> None:
    with (
        make_client() as client,
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(
            "/ws/sessions/" + "x" * 65, headers={"Authorization": f"Bearer {TOKEN}"}
        ),
    ):
        pass


def test_websocket_round_trip_streams_both_channels() -> None:
    with (
        make_client() as client,
        client.websocket_connect(
            "/ws/sessions/s1", headers={"Authorization": f"Bearer {TOKEN}"}
        ) as ws,
    ):
        ws.send_text(utter("t1"))
        frames: list[dict[str, object]] = []
        done = {"conversation": False, "state": False}
        while not all(done.values()):
            frame = ws.receive_json()
            frames.append(frame)
            kind = frame["payload"]["type"]
            if kind == "turn_complete":
                done["conversation"] = True
            if kind == "run_finished":
                done["state"] = True
    assert [f["seq"] for f in frames] == list(range(1, len(frames) + 1))
    assert types(frames, "state")[-1] == "run_finished"


# ------------------------------------------------------------------- real graph on the bus


async def test_graph_engine_streams_real_agent_progress(
    make_harness: Callable[..., Harness], checkpointers: CheckpointerFactory
) -> None:
    """Hermetic, and (``-m integration``) on Postgres, whose saver persists asynchronously:
    every event must carry the state *after* its node, never a stale checkpoint read."""
    h = make_harness()
    async with checkpointers() as saver:
        engine = GraphEngine(build_workflow(h.deps, saver), "s1", chunk_delay_s=0.0)

        async def script(s: DualChannelSession) -> None:
            await s.receive(utter("t1", REQUEST))

        frames = await run_session(engine, script)

    state = [f["payload"] for f in frames if f["channel"] == "state"]
    nodes = [p["node"] for p in state if p["type"] == "node_progress"]  # type: ignore[index]
    assert nodes == [
        "input_guard",
        "supervisor",
        "telemetry_rca",
        "supervisor",
        "sop_rag",
        "supervisor",
        "mes_dispatch",
    ]
    approval_required = state[-3]
    assert approval_required["type"] == "approval_required"  # type: ignore[index]
    assert approval_required["machine_id"] == "CNC-02"  # type: ignore[index]
    assert approval_required["work_order_title"] == "Inspect spindle bearings"  # type: ignore[index]
    assert approval_required["draft"]["sop_id"] == "SOP-CNC-004"  # type: ignore[index]
    reply = state[-2]
    assert reply["type"] == "final_response"  # type: ignore[index]
    assert reply["status"] == "paused_for_approval"  # type: ignore[index]
    assert reply["headline"].startswith("I've diagnosed CNC-02")  # type: ignore[index]
    labels = [s["label"] for s in reply["sections"]]  # type: ignore[index]
    assert labels == ["Diagnosis", "Procedure", "Proposed work order"]
    assert state[-1]["status"] == "paused_for_approval"  # type: ignore[index]
    kinds = [p["type"] for p in state]  # type: ignore[index]
    assert kinds.count("tool_result") == 1  # the anomaly report from telemetry_mcp
    assert kinds.count("retrieval_result") == 1
    progress = [p for p in state if p["type"] == "node_progress"]  # type: ignore[index]
    assert progress[-1]["max_handoffs"] == 5  # type: ignore[index]
    assert progress[-1]["token_usage"]["mes_dispatch"] > 0  # type: ignore[index]
    by_node = {p["node"]: p for p in progress}  # type: ignore[index]
    assert by_node["telemetry_rca"]["token_usage"]["telemetry_rca"] > 0  # type: ignore[index]
    assert by_node["mes_dispatch"]["handoff_count"] == 3  # type: ignore[index]
    assert h.db.count_work_orders() == 0  # the socket can never commit a work order
    assert "turn_complete" in types(frames, "conversation")


# ------------------------------------------------------------------- browser subprotocol


def test_browser_subprotocol_bearer_is_accepted_and_echoed() -> None:
    with (
        make_client() as client,
        client.websocket_connect("/ws/sessions/s1", subprotocols=[BEARER_SUBPROTOCOL, TOKEN]) as ws,
    ):
        assert ws.accepted_subprotocol == BEARER_SUBPROTOCOL
        ws.send_text(utter("t1"))
        assert ws.receive_json()["seq"] == 1


@pytest.mark.parametrize(
    "protocols",
    [[BEARER_SUBPROTOCOL, "wrong"], [BEARER_SUBPROTOCOL], ["other", TOKEN], [TOKEN]],
)
def test_browser_subprotocol_denies_bad_offers(protocols: list[str]) -> None:
    with (
        make_client() as client,
        pytest.raises(WebSocketDisconnect) as info,
        client.websocket_connect("/ws/sessions/s1", subprotocols=protocols),
    ):
        pass
    assert info.value.code == 1008


# ------------------------------------------------------------------------- event mapping


def test_events_for_maps_only_the_updating_node_to_payload_events() -> None:
    state = AgentState(
        raw_input="CNC-02",
        machine_id="CNC-02",
        anomaly_report=AnomalyReport(machines_scanned=("CNC-02",), readings_scanned=3, findings=()),
        token_usage=TokenLedger(supervisor=10),
    )
    rca = events_for("t1", "telemetry_rca", frozenset({"anomaly_report", "rca"}), state)
    assert [type(e) for e in rca] == [NodeProgress, ToolResult]
    assert isinstance(rca[1], ToolResult)
    assert (rca[1].server, rca[1].tool) == ("telemetry_mcp", "detect_anomalies")
    progress = rca[0]
    assert isinstance(progress, NodeProgress)
    assert progress.token_usage.supervisor == 10
    # a later node does not re-announce the earlier tool result
    assert [type(e) for e in events_for("t1", "supervisor", frozenset({"next_step"}), state)] == [
        NodeProgress
    ]


# ------------------------------------------------------------------ reply to the operator

_DRAFT = WorkOrderDraft(
    machine_id="CNC-04",
    title="Tool breakage response",
    description="Per SOP-CNC-002 remove fragments.",
    priority="high",
    work_type="corrective",
    sop_id="SOP-CNC-002",
    related_alarm_code="TOOL-BRK",
)
_RCA = RcaFinding(
    machine_id="CNC-04",
    probable_cause="tool_breakage",
    confidence=0.9,
    evidence="spindle_load_pct peaked at 131 vs threshold 110",
    recommended_sop_id="SOP-CNC-002",
)
_SOP = SopAnswer(
    answer="Per SOP-CNC-002 (6. Detection): stop the feed.", cited_sop_ids=("SOP-CNC-002",)
)


def labels(reply: FinalResponse) -> list[str]:
    return [s.label for s in reply.sections]


def test_final_response_for_a_paused_work_order_cites_its_sources() -> None:
    state = AgentState(
        raw_input="x", machine_id="CNC-04", rca=_RCA, sop_answer=_SOP, work_order_draft=_DRAFT
    )
    reply = final_response("t1", "paused_for_approval", state)
    assert reply.headline.startswith("I've diagnosed CNC-04")
    assert labels(reply) == ["Diagnosis", "Procedure", "Proposed work order"]
    assert [s.source for s in reply.sections] == ["SOP-CNC-002"] * 3
    assert "tool breakage (90% confidence)" in reply.sections[0].text
    assert reply.next_step is not None
    assert "approv" in reply.next_step


def test_final_response_after_approval_names_the_work_order() -> None:
    receipt = WorkOrderReceipt(
        work_order_id="WO-000042",
        machine_id="CNC-04",
        title=_DRAFT.title,
        priority="high",
        work_type="corrective",
        status="open",
        created_by="maintenance_agent",
        approved_by="supervisor-1",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    state = AgentState(raw_input="x", rca=_RCA, work_order_draft=_DRAFT, work_order_receipt=receipt)
    reply = final_response("t1", "completed", state)
    assert reply.headline == "Done: work order WO-000042 is open for CNC-04."
    assert labels(reply) == ["Diagnosis", "Work order"]
    assert "Approved by supervisor-1" in reply.sections[-1].text


def test_final_response_for_a_question_is_the_cited_answer() -> None:
    reply = final_response("t1", "completed", AgentState(raw_input="x", sop_answer=_SOP))
    assert reply.headline == "Here is the answer from SOP-CNC-002."
    assert labels(reply) == ["Procedure"]
    assert reply.next_step is None


def test_final_response_never_invents_a_diagnosis() -> None:
    unknown = _RCA.model_copy(update={"probable_cause": "unknown", "recommended_sop_id": None})
    reply = final_response(
        "t1", "paused_for_approval", AgentState(raw_input="x", rca=unknown, work_order_draft=_DRAFT)
    )
    assert reply.headline.startswith("I've checked CNC-04")
    assert reply.sections[0].text.startswith("No fault found")
    degraded = AgentState(raw_input="x", machine_id="CNC-07", degraded=("telemetry_rca",))
    reply = final_response("t1", "paused_for_approval", degraded)
    assert reply.sections[0].text.startswith("Sensor data for CNC-07 was unavailable")


@pytest.mark.parametrize(
    ("reason", "start"),
    [
        ("prompt_injection", "I can't act on that request"),
        ("handoff_limit", "I stopped before finishing"),
        ("approval_rejected", "Understood: the work order was rejected"),
    ],
)
def test_final_response_explains_why_a_run_stopped(reason: TerminationReason, start: str) -> None:
    state = AgentState(raw_input="x", terminated=reason, work_order_draft=_DRAFT)
    reply = final_response("t1", "terminated", state)
    assert reply.headline.startswith(start)
    assert reply.next_step
    expected = "Rejected work order" if reason == "approval_rejected" else "Proposed work order"
    assert labels(reply) == [expected]


# ------------------------------------------------------------------- approval endpoint auth

APPROVER_TOKEN = "approver-token"  # noqa: S105 - test credential
OPERATOR_AS_APPROVER = "operator-token"
SECRET = SecretStr("unit-test-approval-secret-0123456789")


def approver_verifier(token: str | None) -> Principal | None:
    if token == APPROVER_TOKEN:
        return Principal(subject="sup-1", scopes=ROLE_SCOPES["maintenance_supervisor"])
    if token == OPERATOR_AS_APPROVER:
        return Principal(subject="op-1", scopes=ROLE_SCOPES["operator"])
    return None


@dataclass
class NeverPausedEngine(FakeEngine):
    async def pending_approval(self, turn_id: str) -> WorkOrderDraft | None:
        return None

    async def approve(
        self, turn_id: str, approval_token: SecretStr, approver: str
    ) -> AsyncIterator[StateEvent]:
        raise AssertionError("must not resume")
        yield  # pragma: no cover

    async def reject(self, turn_id: str, approver: str) -> AsyncIterator[StateEvent]:
        raise AssertionError("must not reject")
        yield  # pragma: no cover


def approval_client(audit: InMemoryAuditSink) -> TestClient:
    app = create_app(
        lambda _s, _id: NeverPausedEngine(),
        lambda token: "operator-1" if token == TOKEN else None,
        approvals=ApprovalGate(verifier=approver_verifier, secret=SECRET, audit=audit),
    )
    return TestClient(app)


@pytest.mark.parametrize(
    ("headers", "code", "subject"),
    [
        ({}, 401, None),
        ({"Authorization": "Bearer forged"}, 401, None),
        ({"Authorization": f"Bearer {TOKEN}"}, 401, None),  # an operator socket token
        ({"Authorization": f"Bearer {OPERATOR_AS_APPROVER}"}, 403, "op-1"),  # lacks the scope
    ],
)
def test_approval_endpoint_denies_and_audits(
    headers: dict[str, str], code: int, subject: str | None
) -> None:
    audit = InMemoryAuditSink()
    with approval_client(audit) as client:
        response = client.post(
            "/api/sessions/s1/turns/t1/approval", json={"decision": "approve"}, headers=headers
        )
    assert response.status_code == code
    (event,) = audit.events
    assert event.decision == "deny"
    assert event.tool == "approve_work_order"
    assert event.principal_subject == subject
    assert event.scopes_required == ("workorder:approve",)


def test_approval_endpoint_conflicts_when_nothing_is_paused() -> None:
    audit = InMemoryAuditSink()
    with approval_client(audit) as client:
        response = client.post(
            "/api/sessions/s1/turns/t1/approval",
            json={"decision": "reject"},
            headers={"Authorization": f"Bearer {APPROVER_TOKEN}"},
        )
    assert response.status_code == 409
    assert [e.decision for e in audit.events] == ["allow"]


def test_approval_endpoint_validates_ids_and_body() -> None:
    with approval_client(InMemoryAuditSink()) as client:
        auth = {"Authorization": f"Bearer {APPROVER_TOKEN}"}
        assert (
            client.post(
                "/api/sessions/bad!id/turns/t1/approval", json={"decision": "approve"}, headers=auth
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/sessions/s1/turns/t1/approval", json={"decision": "maybe"}, headers=auth
            ).status_code
            == 422
        )


def test_approvals_and_console_are_off_unless_configured() -> None:
    with make_client() as client:
        assert (
            client.post(
                "/api/sessions/s1/turns/t1/approval", json={"decision": "approve"}
            ).status_code
            == 404
        )
        assert client.get("/api/console/config").status_code == 404
        page = client.get("/")
    assert page.status_code == 200
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
