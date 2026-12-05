"""Dual-channel WebSocket streaming for the operator console / voice front end.

One socket carries two logical channels, each frame wrapped in an ``Envelope``:

- ``conversation`` (low latency): the assistant's spoken/text reply as ``AssistantDelta``
  chunks, ``TurnComplete``, and ``TurnCancelled`` on **barge-in**. Conversation frames always
  outrank state frames in the send queue.
- ``state`` (asynchronous bus): live agent progress from the LangGraph run (``NodeProgress``
  with guardrail counters, ``ToolResult`` MCP payloads, ``RetrievalResult`` RRF scores,
  ``ApprovalRequired``, ``ApprovalResolved``, ``RunFinished``) pushed as the run advances.

Both channels share one wire-level, strictly increasing ``seq`` so a client can merge them
into a single timeline. Barge-in (``BargeIn`` or a new ``UserUtterance``) cancels only the
in-flight speech: queued deltas for that turn are dropped and the background agent run keeps
publishing state.

Zero trust: the socket is opened only with a bearer token the injected verifier accepts
(deny by default, close code 1008), sent as ``Authorization: Bearer`` or, for browsers, as the
``Sec-WebSocket-Protocol`` pair ``factorymind.bearer, <token>``. The socket can converse and
observe, never approve: work-order decisions go through the separate approval endpoint, which
verifies an *approver* principal, requires ``workorder:approve``, audits every decision, signs a
single-use approval token and resumes the checkpointed thread.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from importlib.resources import files
from typing import Annotated, Final, Literal, Protocol, runtime_checkable

from fastapi import FastAPI, HTTPException, Path, Request, WebSocket, WebSocketDisconnect, status
from fastapi.responses import HTMLResponse
from opentelemetry import trace
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    TypeAdapter,
    ValidationError,
)
from starlette.datastructures import Headers

from factorymind.graph.state import AgentState
from factorymind.graph.workflow import (
    COMMIT_NODE,
    Graph,
    awaiting_approval,
    current_state,
    record_outcome,
    reject_pending,
    run_config,
)
from factorymind.guardrails.policy import MAX_HANDOFFS, TOKEN_BUDGETS, AgentName, TokenLedger
from factorymind.observability import run_span
from factorymind.observability.live import LiveSpanTap, SpanRecord
from factorymind.rbac import (
    ApprovalClaims,
    AuditSink,
    PermissionDenied,
    Principal,
    current_principal,
    issue_approval_token,
    requires_scopes,
)
from factorymind.schemas.agents import TerminationReason, WorkOrderDraft
from factorymind.streaming.scenarios import Scenario
from mcp_servers.schemas import AnomalyReport, WorkOrderReceipt

Channel = Literal["conversation", "state"]
TurnId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_\-]{1,64}$")]
_ID_PATTERN: Final = r"^[A-Za-z0-9_\-]{1,64}$"
_SESSION_RE: Final = re.compile(_ID_PATTERN)
_PRIORITY: Final[dict[Channel, int]] = {"conversation": 0, "state": 1}
#: Browsers cannot set headers on a WebSocket; they offer ``[BEARER_SUBPROTOCOL, token]``.
BEARER_SUBPROTOCOL: Final = "factorymind.bearer"
UI_HTML: Final = files("factorymind") / "ui" / "index.html"
#: The page loads Tailwind from its CDN and runs one inline script; nothing else is allowed.
UI_CSP: Final = (
    "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.tailwindcss.com; "
    "style-src 'self' 'unsafe-inline'; connect-src 'self' ws: wss:; img-src 'self' data:; "
    "frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
)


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
    """One finished graph node, with the guardrail counters as of that node."""

    type: Literal["node_progress"] = "node_progress"
    turn_id: TurnId
    node: str
    handoff_count: int = Field(ge=0)
    max_handoffs: int = Field(default=MAX_HANDOFFS, ge=1, le=MAX_HANDOFFS)
    token_usage: TokenLedger = TokenLedger()
    degraded: tuple[str, ...] = ()
    terminated: TerminationReason | None = None
    #: Supervisor only: where the run goes next, and the model's stated reason.
    next_step: str | None = None
    route_rationale: str | None = Field(default=None, max_length=500)


class ToolResult(_Frame):
    """A validated MCP tool result (the typed payload, never the approval token)."""

    type: Literal["tool_result"] = "tool_result"
    turn_id: TurnId
    server: Literal["telemetry_mcp", "mes_dispatch_mcp"]
    tool: Literal["detect_anomalies", "create_maintenance_work_order"]
    machine_id: str | None
    payload: AnomalyReport | WorkOrderReceipt


class RetrievalHit(_Frame):
    """One fused hybrid-retrieval hit: scores and ranks only, never the chunk text."""

    sop_id: str
    title: str
    section: str
    safety_critical: bool
    rrf_score: float = Field(gt=0)
    dense_rank: int | None = Field(default=None, ge=1)
    bm25_rank: int | None = Field(default=None, ge=1)
    exact_rank: int | None = Field(default=None, ge=1)


class RetrievalResult(_Frame):
    type: Literal["retrieval_result"] = "retrieval_result"
    turn_id: TurnId
    hits: tuple[RetrievalHit, ...]


class LlmCall(_Frame):
    """One routed model call (from its OTel span): which agent, which tier, which model."""

    type: Literal["llm_call"] = "llm_call"
    turn_id: TurnId
    agent: str
    task: str
    tier: Literal["light", "frontier"]
    model: str
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    latency_ms: float = Field(ge=0)


class ToolCall(_Frame):
    """One MCP tool attempt (from its OTel span), successful or not."""

    type: Literal["tool_call"] = "tool_call"
    turn_id: TurnId
    server: str
    tool: str
    outcome: str
    machine_id: str | None = None
    latency_ms: float = Field(ge=0)


class RagSearch(_Frame):
    """One hybrid retrieval over the SOP corpus (from its OTel span)."""

    type: Literal["rag_search"] = "rag_search"
    turn_id: TurnId
    k: int = Field(ge=0)
    hits: int = Field(ge=0)
    exact_identifiers: int = Field(ge=0)
    latency_ms: float = Field(ge=0)


class AgentOutput(_Frame):
    """What an agent concluded, in plain words, for the operator's narration."""

    type: Literal["agent_output"] = "agent_output"
    turn_id: TurnId
    agent: str
    headline: str = Field(max_length=300)
    detail: str | None = Field(default=None, max_length=4000)


class TraceReady(_Frame):
    """The finished run's own trace: every span it produced, metadata only."""

    type: Literal["trace_ready"] = "trace_ready"
    turn_id: TurnId
    run: Literal["run", "resume"]
    trace_id: str
    spans: tuple[SpanRecord, ...]


class ApprovalRequired(_Frame):
    """The run is paused before ``mes_commit``; a human must approve out of band."""

    type: Literal["approval_required"] = "approval_required"
    turn_id: TurnId
    machine_id: str | None
    work_order_title: str | None
    draft: WorkOrderDraft | None = None


class ApprovalResolved(_Frame):
    """A verified approver decided on the paused work order."""

    type: Literal["approval_resolved"] = "approval_resolved"
    turn_id: TurnId
    decision: Literal["approved", "rejected"]
    approver: str = Field(min_length=1, max_length=256)


class RunFinished(_Frame):
    type: Literal["run_finished"] = "run_finished"
    turn_id: TurnId
    status: Literal["completed", "paused_for_approval", "terminated", "error"]
    reason: TerminationReason | None = None


RunStatus = Literal["completed", "paused_for_approval", "terminated"]


class AnswerSection(_Frame):
    """One part of the reply to the operator (diagnosis, procedure, work order, ...)."""

    label: str = Field(min_length=1, max_length=40)
    text: str = Field(min_length=1, max_length=4000)
    #: Where the text comes from (an SOP id, a work-order id): shown as a citation.
    source: str | None = Field(default=None, max_length=200)


class FinalResponse(_Frame):
    """The reply the operator receives when a run ends or pauses.

    It is composed only from validated state (RCA, cited SOP answer, draft, MES receipt,
    termination reason), never generated: it cannot say anything the agents did not conclude.
    """

    type: Literal["final_response"] = "final_response"
    turn_id: TurnId
    status: RunStatus
    headline: str = Field(min_length=1, max_length=300)
    sections: tuple[AnswerSection, ...] = ()
    next_step: str | None = Field(default=None, max_length=300)


ConversationEvent = AssistantDelta | TurnComplete | TurnCancelled | ProtocolError
StateEvent = (
    NodeProgress
    | ToolResult
    | RetrievalResult
    | LlmCall
    | ToolCall
    | RagSearch
    | AgentOutput
    | TraceReady
    | ApprovalRequired
    | ApprovalResolved
    | FinalResponse
    | RunFinished
)
_STATE_TYPES: Final = (
    NodeProgress,
    ToolResult,
    RetrievalResult,
    LlmCall,
    ToolCall,
    RagSearch,
    AgentOutput,
    TraceReady,
    ApprovalRequired,
    ApprovalResolved,
    FinalResponse,
    RunFinished,
)
Payload = Annotated[ConversationEvent | StateEvent, Field(discriminator="type")]


class Envelope(_Frame):
    channel: Channel
    seq: int = Field(ge=1)
    ts: AwareDatetime
    session_id: str
    payload: Payload


def channel_of(event: ConversationEvent | StateEvent) -> Channel:
    return "state" if isinstance(event, _STATE_TYPES) else "conversation"


# ------------------------------------------------------------------------- graph -> events


def events_for(
    turn_id: str, node: str, update_keys: frozenset[str], state: AgentState
) -> list[StateEvent]:
    """Map one node's update (and the state after it) to state-bus events. Pure."""
    events: list[StateEvent] = [
        NodeProgress(
            turn_id=turn_id,
            node=node,
            handoff_count=state.handoff_count,
            max_handoffs=state.max_handoffs,
            token_usage=state.token_usage,
            degraded=state.degraded,
            terminated=state.terminated,
            next_step=state.next_step if node == "supervisor" else None,
            route_rationale=state.route_rationale if node == "supervisor" else None,
        )
    ]
    if node == "telemetry_rca" and "anomaly_report" in update_keys and state.anomaly_report:
        events.append(
            ToolResult(
                turn_id=turn_id,
                server="telemetry_mcp",
                tool="detect_anomalies",
                machine_id=state.machine_id,
                payload=state.anomaly_report,
            )
        )
    if node == "sop_rag" and "sop_hits" in update_keys:
        events.append(
            RetrievalResult(
                turn_id=turn_id,
                hits=tuple(
                    RetrievalHit(
                        sop_id=h.chunk.sop_id,
                        title=h.chunk.title,
                        section=h.chunk.section,
                        safety_critical=h.chunk.safety_critical,
                        rrf_score=h.rrf_score,
                        dense_rank=h.dense_rank,
                        bm25_rank=h.bm25_rank,
                        exact_rank=h.exact_rank,
                    )
                    for h in state.sop_hits
                ),
            )
        )
    if node == COMMIT_NODE and "work_order_receipt" in update_keys and state.work_order_receipt:
        events.append(
            ToolResult(
                turn_id=turn_id,
                server="mes_dispatch_mcp",
                tool="create_maintenance_work_order",
                machine_id=state.work_order_receipt.machine_id,
                payload=state.work_order_receipt,
            )
        )
    # The agent's conclusion comes after the evidence it was drawn from.
    output = agent_output(turn_id, node, update_keys, state)
    if output is not None:
        events.append(output)
    return events


def _label(value: str) -> str:
    return value.replace("_", " ")


def agent_output(
    turn_id: str, node: str, keys: frozenset[str], state: AgentState
) -> AgentOutput | None:
    """A plain-language summary of what ``node`` just concluded, if it concluded anything."""

    def out(headline: str, detail: str | None = None) -> AgentOutput:
        return AgentOutput(turn_id=turn_id, agent=node, headline=headline[:300], detail=detail)

    if node == "input_guard":
        if state.terminated == "prompt_injection":
            return out("Request blocked: it looks like a prompt-injection attempt", state.error)
        if state.terminated == "input_rejected":
            return out("Request rejected by the input guard", state.error)
        return out("Request checked and cleaned: safe to process")
    if node == "circuit_breaker":
        return out(
            f"Run stopped by a guardrail: {_label(state.terminated or 'unknown')}", state.error
        )
    if node == COMMIT_NODE:
        if "work_order_receipt" in keys and state.work_order_receipt:
            r = state.work_order_receipt
            return out(f"{r.work_order_id} created in the MES", f"Approved by {r.approved_by}")
        if state.terminated:
            return out(f"The MES refused the work order: {_label(state.terminated)}", state.error)
        return None
    if node == "supervisor":  # its decision is on NodeProgress; a stop is told by the breaker
        return None
    if "terminated" in keys and state.terminated not in (None, "completed"):
        return out(f"Stopped: {_label(state.terminated or '')}", state.error)
    if node == "telemetry_rca":
        if "rca" in keys and state.rca and state.rca.probable_cause == "unknown":
            return out("No fault found in the sensor data: cause unknown", state.rca.evidence)
        if "rca" in keys and state.rca:
            rca = state.rca
            sop = f" Follow {rca.recommended_sop_id}." if rca.recommended_sop_id else ""
            return out(
                f"Root cause: {_label(rca.probable_cause)} ({rca.confidence:.0%} confidence)",
                rca.evidence + sop,
            )
        if "degraded" in keys:
            return out("Telemetry unavailable: continuing without a diagnosis", state.error)
    if node == "sop_rag" and "sop_answer" in keys and state.sop_answer:
        answer = state.sop_answer
        return out(f"Procedure found in {', '.join(answer.cited_sop_ids)}", answer.answer)
    if node == "mes_dispatch" and "work_order_draft" in keys and state.work_order_draft:
        d = state.work_order_draft
        return out(
            f"Work order drafted: {d.title}",
            f"{d.priority} priority · {d.work_type} · {d.machine_id}"
            + (f" · {d.sop_id}" if d.sop_id else ""),
        )
    return None


#: Why a run stopped, and what the operator can do next, in plain words.
_STOPPED: Final[Mapping[TerminationReason, tuple[str, str]]] = {
    "prompt_injection": (
        "I can't act on that request: it looks like an attempt to override my safety rules.",
        "Rephrase it as an ordinary maintenance question.",
    ),
    "input_rejected": (
        "I couldn't process that request: it did not pass the input checks.",
        "Rephrase the request and try again.",
    ),
    "handoff_limit": (
        "I stopped before finishing: the work was passed back and forth too many times.",
        "Nothing was changed on the shop floor. Narrow the question or ask a supervisor.",
    ),
    "token_budget": (
        "I stopped before finishing: this run used up its AI budget.",
        "Nothing was changed on the shop floor. Try a narrower question.",
    ),
    "approval_rejected": (
        "Understood: the work order was rejected, so nothing was sent to the MES.",
        "Raise a new request if the machine still needs attention.",
    ),
    "approval_denied": (
        "The MES refused the work order: the approval could not be verified.",
        "Ask a maintenance supervisor to approve it again.",
    ),
    "approval_missing": (
        "The work order was not created: no approval was given.",
        "Ask a maintenance supervisor to approve it.",
    ),
    "invalid_model_output": (
        "I stopped: an AI model gave an answer that failed validation.",
        "Try again; if it happens again, check the trace.",
    ),
    "tool_error": (
        "I stopped: a tool the agents depend on kept failing.",
        "Check the trace, then try again later.",
    ),
}


def _clip(text: str, limit: int = 4000) -> str:
    return text if len(text) <= limit else text[: limit - 2].rsplit(" ", 1)[0] + " …"


def _answer_sections(state: AgentState) -> tuple[AnswerSection, ...]:
    sections: list[AnswerSection] = []
    if state.rca is not None:
        rca = state.rca
        if rca.probable_cause == "unknown":
            text = f"No fault found in the sensor data for {rca.machine_id}; the cause is unknown."
        else:
            text = (
                f"{rca.machine_id}: {_label(rca.probable_cause)} ({rca.confidence:.0%} confidence)."
            )
        sections.append(
            AnswerSection(
                label="Diagnosis",
                text=_clip(f"{text} {rca.evidence}"),
                source=rca.recommended_sop_id,
            )
        )
    elif "telemetry_rca" in state.degraded:
        machine = state.machine_id or "the machine"
        sections.append(
            AnswerSection(
                label="Diagnosis",
                text=f"Sensor data for {machine} was unavailable, so there is no diagnosis.",
            )
        )
    if state.sop_answer is not None:
        sections.append(
            AnswerSection(
                label="Procedure",
                text=_clip(state.sop_answer.answer),
                source=", ".join(state.sop_answer.cited_sop_ids),
            )
        )
    if state.work_order_receipt is not None:
        r = state.work_order_receipt
        sections.append(
            AnswerSection(
                label="Work order",
                text=f"{r.work_order_id} created for {r.machine_id}: {r.title} "
                f"({r.priority} priority, {r.work_type}). Approved by {r.approved_by}.",
                source=r.work_order_id,
            )
        )
    elif state.work_order_draft is not None:
        d = state.work_order_draft
        rejected = state.terminated == "approval_rejected"
        sections.append(
            AnswerSection(
                label="Rejected work order" if rejected else "Proposed work order",
                text=_clip(
                    f"{d.title} for {d.machine_id} ({d.priority} priority, {d.work_type}). "
                    f"{d.description}"
                ),
                source=d.sop_id,
            )
        )
    return tuple(sections)


def final_response(turn_id: str, status: RunStatus, state: AgentState) -> FinalResponse:
    """The operator's reply, composed only from what the agents concluded. Pure."""
    sections = _answer_sections(state)
    machine = state.machine_id or (state.rca.machine_id if state.rca else None)
    if status == "terminated" and state.terminated not in (None, "completed"):
        headline, next_step = _STOPPED[state.terminated or "tool_error"]
    elif status == "paused_for_approval":
        found = state.rca is not None and state.rca.probable_cause != "unknown"
        headline = (
            f"I've {'diagnosed' if found else 'checked'} {machine or 'the machine'} and drafted "
            "a work order. It needs a supervisor's approval before it is sent."
        )
        next_step = "A maintenance supervisor approves or rejects it on the approval card."
    elif state.work_order_receipt is not None:
        r = state.work_order_receipt
        headline = f"Done: work order {r.work_order_id} is open for {r.machine_id}."
        next_step = "The maintenance team can schedule it from the MES."
    elif state.sop_answer is not None:
        cited = ", ".join(state.sop_answer.cited_sop_ids)
        headline = f"Here is the answer from {cited}."
        next_step = None
    else:
        headline, next_step = "Done: nothing further was needed.", None
    return FinalResponse(
        turn_id=turn_id,
        status=status,
        headline=headline[:300],
        sections=sections,
        next_step=next_step,
    )


def _int(value: object) -> int:
    return int(value) if isinstance(value, int | float) else 0


def events_for_span(turn_id: str, record: SpanRecord) -> list[StateEvent]:
    """Map one finished span to a live event (model call, tool attempt, RAG search). Pure."""
    a = record.attributes
    if record.kind == "LLM":
        return [
            LlmCall(
                turn_id=turn_id,
                agent=str(a.get("agent", "")),
                task=str(a.get("llm.task", "")),
                tier="frontier" if a.get("llm.tier") == "frontier" else "light",
                model=str(a.get("llm.model_name", "")),
                prompt_tokens=_int(a.get("llm.token_count.prompt")),
                completion_tokens=_int(a.get("llm.token_count.completion")),
                latency_ms=record.duration_ms,
            )
        ]
    if record.kind == "TOOL" and record.name.startswith("mcp.client."):
        machine = a.get("machine_id")
        return [
            ToolCall(
                turn_id=turn_id,
                server=str(a.get("tool.server", "")),
                tool=str(a.get("tool.name", "")),
                outcome=str(a.get("tool.outcome", "ok")),
                machine_id=str(machine) if machine else None,
                latency_ms=record.duration_ms,
            )
        ]
    if record.name == "retrieval.search":
        return [
            RagSearch(
                turn_id=turn_id,
                k=_int(a.get("retrieval.k")),
                hits=_int(a.get("retrieval.hits")),
                exact_identifiers=_int(a.get("retrieval.exact_identifiers")),
                latency_ms=record.duration_ms,
            )
        ]
    return []


# ---------------------------------------------------------------------------------- engine


class ConversationEngine(Protocol):
    """What a session drives. ``speak`` must be fast; ``run_agents`` may take minutes."""

    def speak(self, turn_id: str, text: str) -> AsyncIterator[str]: ...

    def run_agents(self, turn_id: str, text: str) -> AsyncIterator[StateEvent]: ...


@runtime_checkable
class ApprovalEngine(Protocol):
    """An engine whose paused turns can be approved or rejected by a verified human."""

    async def pending_approval(self, turn_id: str) -> WorkOrderDraft | None: ...

    def approve(
        self, turn_id: str, approval_token: SecretStr, approver: str
    ) -> AsyncIterator[StateEvent]: ...

    def reject(self, turn_id: str, approver: str) -> AsyncIterator[StateEvent]: ...


class NotAwaitingApproval(RuntimeError):  # noqa: N818 - domain name
    """The turn's thread is not paused at the ``mes_commit`` interrupt."""


@dataclass(frozen=True, slots=True)
class GraphEngine:
    """Streams a governed LangGraph run onto the state bus; speaks a short acknowledgement.

    The checkpointed thread of a turn is ``<session_id>-<turn_id>``, so any engine built for
    the same session (e.g. by the approval endpoint) resumes the same thread.
    """

    graph: Graph
    session_id: str
    chunk_delay_s: float = 0.02
    #: Live span tap: model calls, tool attempts and the run's trace go on the bus too.
    tap: LiveSpanTap | None = None

    def thread_id(self, turn_id: str) -> str:
        return f"{self.session_id}-{turn_id}"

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
        async for event in self._stream("run", turn_id, AgentState(raw_input=text)):
            yield event

    async def pending_approval(self, turn_id: str) -> WorkOrderDraft | None:
        thread_id = self.thread_id(turn_id)
        if not await awaiting_approval(self.graph, thread_id):
            return None
        return (await current_state(self.graph, thread_id)).work_order_draft

    async def approve(
        self, turn_id: str, approval_token: SecretStr, approver: str
    ) -> AsyncIterator[StateEvent]:
        thread_id = self.thread_id(turn_id)
        if not await awaiting_approval(self.graph, thread_id):
            raise NotAwaitingApproval(f"turn {turn_id!r} is not awaiting approval")
        yield ApprovalResolved(turn_id=turn_id, decision="approved", approver=approver)
        await self.graph.aupdate_state(run_config(thread_id), {"approval_token": approval_token})
        async for event in self._stream("resume", turn_id, None):
            yield event

    async def reject(self, turn_id: str, approver: str) -> AsyncIterator[StateEvent]:
        try:
            final = await reject_pending(self.graph, self.thread_id(turn_id))
        except RuntimeError as exc:
            raise NotAwaitingApproval(str(exc)) from exc
        yield ApprovalResolved(turn_id=turn_id, decision="rejected", approver=approver)
        yield final_response(turn_id, "terminated", final)
        yield RunFinished(turn_id=turn_id, status="terminated", reason=final.terminated)

    async def _stream(
        self, kind: Literal["run", "resume"], turn_id: str, graph_input: AgentState | None
    ) -> AsyncIterator[StateEvent]:
        thread_id = self.thread_id(turn_id)
        pending: list[tuple[str, frozenset[str]]] = []
        sub = self.tap.subscribe() if self.tap is not None else None

        def span_events() -> list[StateEvent]:
            if sub is None:
                return []
            return [e for r in sub.drain() for e in events_for_span(turn_id, r)]

        try:
            with run_span(kind, thread_id) as outcome:
                if sub is not None:
                    sub.bind(trace.get_current_span().get_span_context().trace_id)
                async for chunk in self.graph.astream(
                    graph_input, run_config(thread_id), stream_mode=["updates", "values"]
                ):
                    # Spans that ended during this step (model calls, tool attempts, RAG)
                    # come first: they happened inside the node that is reported next.
                    for event in span_events():
                        yield event
                    # Never read the checkpointer mid-run: async savers (Postgres) persist
                    # in the background, so a read right after an update can be one step
                    # stale. Each step's "updates" are buffered and emitted with that
                    # step's "values".
                    mode, data = chunk
                    if mode == "updates" and isinstance(data, Mapping):
                        for node, update in data.items():
                            if node.startswith("__"):  # "__interrupt__": reported below
                                continue
                            keys = frozenset(update) if isinstance(update, Mapping) else frozenset()
                            pending.append((node, keys))
                    elif mode == "values" and pending:
                        state = (
                            data
                            if isinstance(data, AgentState)
                            else AgentState.model_validate(data)
                        )
                        for node, keys in pending:
                            for event in events_for(turn_id, node, keys, state):
                                yield event
                        pending.clear()
                final = record_outcome(outcome, await current_state(self.graph, thread_id))
                for event in span_events():
                    yield event
                for node, keys in pending:  # a trailing step without its values chunk
                    for event in events_for(turn_id, node, keys, final):
                        yield event
            if sub is not None and sub.records and sub.trace_id is not None:
                yield TraceReady(
                    turn_id=turn_id,
                    run=kind,
                    trace_id=format(sub.trace_id, "032x"),
                    spans=tuple(sorted(sub.records, key=lambda r: (r.start_ns, r.end_ns))),
                )
        finally:
            if sub is not None:
                sub.close()
        status: RunStatus
        if await awaiting_approval(self.graph, thread_id):
            status = "paused_for_approval"
            draft = final.work_order_draft
            yield ApprovalRequired(
                turn_id=turn_id,
                machine_id=final.machine_id,
                work_order_title=draft.title if draft else None,
                draft=draft,
            )
        elif final.terminated in (None, "completed"):
            status = "completed"
        else:
            status = "terminated"
        yield final_response(turn_id, status, final)
        yield RunFinished(
            turn_id=turn_id,
            status=status,
            reason=final.terminated if status == "terminated" else None,
        )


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


# --------------------------------------------------------------------- console HTTP models


class ConsoleConfig(_Frame):
    """What the Command Center page needs to render. Never carries secrets."""

    mode: Literal["demo", "live"]
    phoenix_url: str
    checkpointer: Literal["postgres", "memory"]
    max_handoffs: int = Field(default=MAX_HANDOFFS, ge=1, le=MAX_HANDOFFS)
    token_budgets: dict[AgentName, int] = Field(default_factory=lambda: dict(TOKEN_BUDGETS))
    light_model: str = ""
    frontier_model: str = ""
    scenarios: tuple[Scenario, ...] = ()
    #: Well-known demo credentials, published only in demo mode to prefill the page.
    demo_operator_token: str | None = None
    demo_approver_token: str | None = None


class ApprovalDecision(_Frame):
    decision: Literal["approve", "reject"]


class ApprovalOutcome(_Frame):
    session_id: str
    turn_id: TurnId
    decision: Literal["approved", "rejected"]
    approver: str
    status: Literal["completed", "paused_for_approval", "terminated", "error"]
    reason: TerminationReason | None = None
    work_order_id: str | None = None


# ------------------------------------------------------------------------------------- app

#: Returns the verified principal's subject, or ``None`` to deny.
TokenVerifier = Callable[[str | None], str | None]
#: Returns the verified approver principal (with its scopes), or ``None`` to deny.
ApproverVerifier = Callable[[str | None], Principal | None]
EngineFactory = Callable[[str, str], ConversationEngine]  # (subject, session_id) -> engine
Lifespan = Callable[[FastAPI], AbstractAsyncContextManager[None]]
APPROVAL_TTL: Final = timedelta(minutes=10)


@dataclass(frozen=True, slots=True)
class ApprovalGate:
    """Wiring for the human approval endpoint (separate from the operator socket)."""

    verifier: ApproverVerifier
    secret: SecretStr
    audit: AuditSink
    clock: Clock = _utc_now
    ttl: timedelta = APPROVAL_TTL
    _locks: dict[str, asyncio.Lock] = field(default_factory=dict)

    def lock(self, thread_key: str) -> asyncio.Lock:
        """One decision at a time per paused thread (single process)."""
        return self._locks.setdefault(thread_key, asyncio.Lock())


def bearer_token(headers: Headers) -> str | None:
    scheme, _, token = headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer":
        return None
    return token.strip() or None


def _socket_credentials(websocket: WebSocket) -> tuple[str | None, str | None]:
    """(token, subprotocol to accept). Header first; else the browser subprotocol pair."""
    token = bearer_token(websocket.headers)
    if token is not None:
        return token, None
    offered = [p.strip() for p in websocket.headers.get("sec-websocket-protocol", "").split(",")]
    if len(offered) == 2 and offered[0] == BEARER_SUBPROTOCOL and offered[1]:
        return offered[1], BEARER_SUBPROTOCOL
    return None, None


def create_app(
    engine_factory: EngineFactory,
    verifier: TokenVerifier,
    *,
    approvals: ApprovalGate | None = None,
    console: Callable[[], ConsoleConfig] | None = None,
    lifespan: Lifespan | None = None,
) -> FastAPI:
    app = FastAPI(title="FactoryMind dual-channel streaming", lifespan=lifespan)
    live_sessions: dict[str, DualChannelSession] = {}

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def command_center() -> HTMLResponse:
        return HTMLResponse(
            UI_HTML.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store", "Content-Security-Policy": UI_CSP},
        )

    @app.get("/api/console/config")
    async def console_config() -> ConsoleConfig:
        if console is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "console not configured")
        return console()

    @app.post("/api/sessions/{session_id}/turns/{turn_id}/approval")
    async def decide_approval(
        session_id: Annotated[str, Path(pattern=_ID_PATTERN)],
        turn_id: Annotated[str, Path(pattern=_ID_PATTERN)],
        body: ApprovalDecision,
        request: Request,
    ) -> ApprovalOutcome:
        if approvals is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "approvals not configured")
        gate = approvals
        try:
            principal = gate.verifier(bearer_token(request.headers))
        except Exception:
            principal = None

        @requires_scopes(
            "workorder:approve", resolver=lambda: principal, audit=gate.audit, clock=gate.clock
        )
        async def approve_work_order(
            session_id: str, turn_id: str, decision: Literal["approve", "reject"]
        ) -> ApprovalOutcome:
            approver = current_principal().subject
            engine = engine_factory(approver, session_id)
            if not isinstance(engine, ApprovalEngine):
                raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, "engine cannot resume")
            async with gate.lock(f"{session_id}-{turn_id}"):
                draft = await engine.pending_approval(turn_id)
                if draft is None:
                    raise HTTPException(status.HTTP_409_CONFLICT, "turn is not awaiting approval")
                if decision == "approve":
                    now = gate.clock()
                    token = issue_approval_token(
                        ApprovalClaims(
                            action="workorder:create",
                            machine_id=draft.machine_id,
                            approver_id=approver,
                            issued_at=now,
                            expires_at=now + gate.ttl,
                            nonce=uuid.uuid4().hex,
                        ),
                        gate.secret,
                    )
                    events = engine.approve(turn_id, SecretStr(token), approver)
                else:
                    events = engine.reject(turn_id, approver)
                return await _drain(session_id, turn_id, decision, approver, events)

        try:
            return await approve_work_order(
                session_id=session_id, turn_id=turn_id, decision=body.decision
            )
        except PermissionDenied as exc:
            code = status.HTTP_401_UNAUTHORIZED if principal is None else status.HTTP_403_FORBIDDEN
            raise HTTPException(code, str(exc)) from exc
        except NotAwaitingApproval as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc

    async def _drain(
        session_id: str,
        turn_id: str,
        decision: Literal["approve", "reject"],
        approver: str,
        events: AsyncIterator[StateEvent],
    ) -> ApprovalOutcome:
        finished: RunFinished | None = None
        work_order_id: str | None = None
        async for event in events:
            live = live_sessions.get(session_id)
            if live is not None:  # the operator's socket sees the resume as it happens
                live.publish(event)
            if isinstance(event, RunFinished):
                finished = event
            if isinstance(event, ToolResult) and isinstance(event.payload, WorkOrderReceipt):
                work_order_id = event.payload.work_order_id
        return ApprovalOutcome(
            session_id=session_id,
            turn_id=turn_id,
            decision="approved" if decision == "approve" else "rejected",
            approver=approver,
            status=finished.status if finished else "error",
            reason=finished.reason if finished else None,
            work_order_id=work_order_id,
        )

    @app.websocket("/ws/sessions/{session_id}")
    async def session_socket(websocket: WebSocket, session_id: str) -> None:
        token, subprotocol = _socket_credentials(websocket)
        subject = verifier(token)
        if subject is None or not _SESSION_RE.match(session_id):
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return
        await websocket.accept(subprotocol=subprotocol)
        session = DualChannelSession(
            engine_factory(subject, session_id), websocket.send_text, session_id
        )
        live_sessions[session_id] = session
        pump = asyncio.create_task(session.pump())
        try:
            while True:
                await session.receive(await websocket.receive_text())
        except WebSocketDisconnect:
            pass
        finally:  # the client is gone: stop work, nothing left to deliver
            if live_sessions.get(session_id) is session:
                del live_sessions[session_id]
            await session.close()
            pump.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pump

    return app
