"""Dual-channel streaming: priority, shared seq, barge-in, auth, real graph state events."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from factorymind.graph.workflow import build_workflow
from factorymind.streaming.dual_channel_ws import (
    AssistantDelta,
    ConversationEngine,
    DualChannelSession,
    GraphEngine,
    NodeProgress,
    RunFinished,
    StateEvent,
    create_app,
)
from tests.backends import checkpointer_factory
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
    make_harness: Callable[..., Harness],
) -> None:
    h = make_harness()
    async with checkpointer_factory("hermetic")() as saver:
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
    assert state[-2] == {
        "type": "approval_required",
        "turn_id": "t1",
        "machine_id": "CNC-02",
        "work_order_title": "Inspect spindle bearings",
    }
    assert state[-1]["status"] == "paused_for_approval"  # type: ignore[index]
    assert h.db.count_work_orders() == 0  # the socket can never commit a work order
    assert "turn_complete" in types(frames, "conversation")
