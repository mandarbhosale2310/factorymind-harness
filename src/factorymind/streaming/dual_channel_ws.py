"""Dual-channel WebSocket streaming for the operator console / voice front end.

One socket carries two logical channels, each frame wrapped in an ``Envelope``:

- ``conversation`` (low latency): the assistant's spoken/text reply as ``AssistantDelta``
  chunks, ``TurnComplete``, and ``TurnCancelled`` on **barge-in**. Conversation frames always
  outrank state frames in the send queue.
- ``state`` (asynchronous bus): live agent progress from the LangGraph run (``NodeProgress``,
  ``ApprovalRequired``, ``RunFinished``) pushed as the background run advances.

Both channels share one wire-level, strictly increasing ``seq`` so a client can merge them
into a single timeline. Barge-in (``BargeIn`` or a new ``UserUtterance``) cancels only the
in-flight speech: queued deltas for that turn are dropped and the background agent run keeps
publishing state.

Zero trust: the socket is opened only with a bearer token the injected verifier accepts
(deny by default, close code 1008). It can converse and observe, never approve: work-order
approval stays on the separate ``approve_and_resume`` path with its signed human token.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Final, Literal, Protocol

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, status
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from factorymind.graph.state import AgentState
from factorymind.graph.workflow import Graph, awaiting_approval, current_state, run_config
from factorymind.schemas.agents import TerminationReason

Channel = Literal["conversation", "state"]
TurnId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_\-]{1,64}$")]
_SESSION_RE: Final = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_PRIORITY: Final[dict[Channel, int]] = {"conversation": 0, "state": 1}


class _Frame(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ------------------------------------------------------------------ client -> server frames


class UserUtterance(_Frame):
    type: Literal["user_utterance"] = "user_utterance"
    turn_id: TurnId
    text: str = Field(min_length=1, max_length=4000)


class BargeIn(_Frame):
    """The operator started speaking: stop talking now."""

    type: Literal["barge_in"] = "barge_in"
    turn_id: TurnId


ClientFrame = Annotated[UserUtterance | BargeIn, Field(discriminator="type")]
_CLIENT_FRAME: Final[TypeAdapter[UserUtterance | BargeIn]] = TypeAdapter(ClientFrame)


# ------------------------------------------------------------------- conversation channel


class AssistantDelta(_Frame):
    type: Literal["assistant_delta"] = "assistant_delta"
    turn_id: TurnId
    text: str


class TurnComplete(_Frame):
    type: Literal["turn_complete"] = "turn_complete"
    turn_id: TurnId


class TurnCancelled(_Frame):
    type: Literal["turn_cancelled"] = "turn_cancelled"
    turn_id: TurnId
    reason: Literal["barge_in", "superseded"]


class ProtocolError(_Frame):
    type: Literal["protocol_error"] = "protocol_error"
    detail: str = Field(max_length=500)


# -------------------------------------------------------------------------- state channel


class NodeProgress(_Frame):
    type: Literal["node_progress"] = "node_progress"
    turn_id: TurnId
    node: str
    handoff_count: int = Field(ge=0)
    degraded: tuple[str, ...] = ()


class ApprovalRequired(_Frame):
    """The run is paused before ``mes_commit``; a human must approve out of band."""

    type: Literal["approval_required"] = "approval_required"
    turn_id: TurnId
    machine_id: str | None
    work_order_title: str | None


class RunFinished(_Frame):
    type: Literal["run_finished"] = "run_finished"
    turn_id: TurnId
    status: Literal["completed", "paused_for_approval", "terminated", "error"]
    reason: TerminationReason | None = None


ConversationEvent = AssistantDelta | TurnComplete | TurnCancelled | ProtocolError
StateEvent = NodeProgress | ApprovalRequired | RunFinished
Payload = Annotated[ConversationEvent | StateEvent, Field(discriminator="type")]


class Envelope(_Frame):
    channel: Channel
    seq: int = Field(ge=1)
    ts: AwareDatetime
    session_id: str
    payload: Payload


def channel_of(event: ConversationEvent | StateEvent) -> Channel:
    return (
        "state"
        if isinstance(event, NodeProgress | ApprovalRequired | RunFinished)
        else ("conversation")
    )


# ---------------------------------------------------------------------------------- engine


class ConversationEngine(Protocol):
    """What a session drives. ``speak`` must be fast; ``run_agents`` may take minutes."""

    def speak(self, turn_id: str, text: str) -> AsyncIterator[str]: ...

    def run_agents(self, turn_id: str, text: str) -> AsyncIterator[StateEvent]: ...


@dataclass(frozen=True, slots=True)
class GraphEngine:
    """Streams a governed LangGraph run onto the state bus; speaks a short acknowledgement."""

    graph: Graph
    session_id: str
    chunk_delay_s: float = 0.02

    async def speak(self, turn_id: str, text: str) -> AsyncIterator[str]:
        machine = re.search(r"\bCNC-\d{2}\b", text)
        reply = (
            f"Understood. I'm checking {machine.group(0) if machine else 'the line'} now; "
            "live progress is on the status panel."
        )
        for word in reply.split(" "):
            await asyncio.sleep(self.chunk_delay_s)
            yield word + " "

    async def run_agents(self, turn_id: str, text: str) -> AsyncIterator[StateEvent]:
        thread_id = f"{self.session_id}-{turn_id}"
        config = run_config(thread_id)
        async for chunk in self.graph.astream(
            AgentState(raw_input=text), config, stream_mode="updates"
        ):
            state = await current_state(self.graph, thread_id)
            for node in chunk:
                if node.startswith("__"):  # "__interrupt__" marker: reported below
                    continue
                yield NodeProgress(
                    turn_id=turn_id,
                    node=node,
                    handoff_count=state.handoff_count,
                    degraded=state.degraded,
                )
        final = await current_state(self.graph, thread_id)
        if await awaiting_approval(self.graph, thread_id):
            draft = final.work_order_draft
            yield ApprovalRequired(
                turn_id=turn_id,
                machine_id=final.machine_id,
                work_order_title=draft.title if draft else None,
            )
            yield RunFinished(turn_id=turn_id, status="paused_for_approval")
        elif final.terminated in (None, "completed"):
            yield RunFinished(turn_id=turn_id, status="completed")
        else:
            yield RunFinished(turn_id=turn_id, status="terminated", reason=final.terminated)


# --------------------------------------------------------------------------------- session

Sender = Callable[[str], Awaitable[None]]
Clock = Callable[[], datetime]


def _utc_now() -> datetime:
    return datetime.now(UTC)


class DualChannelSession:
    """Multiplexes the two channels over one sender with priority and barge-in."""

    def __init__(
        self,
        engine: ConversationEngine,
        send: Sender,
        session_id: str,
        clock: Clock = _utc_now,
    ) -> None:
        self._engine = engine
        self._send = send
        self._session_id = session_id
        self._clock = clock
        # (priority, enqueue order, event); None is the stop sentinel.
        self._outbox: asyncio.PriorityQueue[
            tuple[int, int, ConversationEvent | StateEvent | None]
        ] = asyncio.PriorityQueue()
        self._order = itertools.count()
        self._seq = itertools.count(1)
        self._speech: asyncio.Task[None] | None = None
        self._speech_turn: str | None = None
        self._cancelled_turns: set[str] = set()
        self._runs: set[asyncio.Task[None]] = set()

    # -- outbound -------------------------------------------------------------------------

    def publish(self, event: ConversationEvent | StateEvent) -> None:
        self._outbox.put_nowait((_PRIORITY[channel_of(event)], next(self._order), event))

    async def pump(self) -> None:
        """Single writer: drains the outbox in priority order, stamping the wire ``seq``."""
        while True:
            _, _, event = await self._outbox.get()
            if event is None:
                return
            if isinstance(event, AssistantDelta) and event.turn_id in self._cancelled_turns:
                continue  # barge-in: never play speech that was already superseded
            envelope = Envelope(
                channel=channel_of(event),
                seq=next(self._seq),
                ts=self._clock(),
                session_id=self._session_id,
                payload=event,
            )
            await self._send(envelope.model_dump_json())

    # -- inbound --------------------------------------------------------------------------

    async def receive(self, raw: str) -> None:
        try:
            frame = _CLIENT_FRAME.validate_json(raw)
        except ValidationError as exc:
            self.publish(ProtocolError(detail=f"invalid frame: {exc.error_count()} error(s)"))
            return
        if isinstance(frame, BargeIn):
            await self._cancel_speech("barge_in")
            return
        await self._cancel_speech("superseded")
        self._speech_turn = frame.turn_id
        self._speech = asyncio.create_task(self._speak(frame.turn_id, frame.text))
        run = asyncio.create_task(self._run(frame.turn_id, frame.text))
        self._runs.add(run)
        run.add_done_callback(self._runs.discard)

    async def _cancel_speech(self, reason: Literal["barge_in", "superseded"]) -> None:
        task, turn = self._speech, self._speech_turn
        if task is None or turn is None or task.done():
            return
        self._cancelled_turns.add(turn)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        self.publish(TurnCancelled(turn_id=turn, reason=reason))

    async def _speak(self, turn_id: str, text: str) -> None:
        async for chunk in self._engine.speak(turn_id, text):
            self.publish(AssistantDelta(turn_id=turn_id, text=chunk))
        self.publish(TurnComplete(turn_id=turn_id))

    async def _run(self, turn_id: str, text: str) -> None:
        try:
            async for event in self._engine.run_agents(turn_id, text):
                self.publish(event)
        except asyncio.CancelledError:
            raise
        except Exception:  # the bus reports failure; details stay in server logs/traces
            self.publish(RunFinished(turn_id=turn_id, status="error"))

    async def wait_idle(self) -> None:
        """Wait for speech and background runs to finish (tests, graceful shutdown)."""
        pending = [t for t in (self._speech, *self._runs) if t is not None]
        await asyncio.gather(*pending, return_exceptions=True)

    async def close(self) -> None:
        tasks = [t for t in (self._speech, *self._runs) if t is not None and not t.done()]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._outbox.put_nowait((99, next(self._order), None))


# ------------------------------------------------------------------------------------- app

#: Returns the verified principal's subject, or ``None`` to deny.
TokenVerifier = Callable[[str | None], str | None]
EngineFactory = Callable[[str, str], ConversationEngine]  # (subject, session_id) -> engine


def _bearer(websocket: WebSocket) -> str | None:
    header = websocket.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer":
        return None
    return token.strip() or None


def create_app(engine_factory: EngineFactory, verifier: TokenVerifier) -> FastAPI:
    app = FastAPI(title="FactoryMind dual-channel streaming")

    @app.websocket("/ws/sessions/{session_id}")
    async def session_socket(websocket: WebSocket, session_id: str) -> None:
        subject = verifier(_bearer(websocket))
        if subject is None or not _SESSION_RE.match(session_id):
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return
        await websocket.accept()
        session = DualChannelSession(
            engine_factory(subject, session_id), websocket.send_text, session_id
        )
        pump = asyncio.create_task(session.pump())
        try:
            while True:
                await session.receive(await websocket.receive_text())
        except WebSocketDisconnect:
            pass
        finally:  # the client is gone: stop work, nothing left to deliver
            await session.close()
            pump.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pump

    return app
