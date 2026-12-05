"""Supervisor workflow: Telemetry/RCA, SOP RAG and MES dispatch behind a governed router.

Topology::

    START -> input_guard -> supervisor -> {telemetry_rca, sop_rag} -> supervisor ...
                     |            +--> mes_dispatch -> [interrupt] mes_commit -> END
                     v            v
                    END    circuit_breaker -> END        (finish -> END)

- ``input_guard`` sanitizes the operator request; injections end the run before any model.
- ``supervisor`` enforces the handoff ceiling and token budgets, then asks the light model.
  Every supervisor -> worker edge is one handoff.
- The graph is compiled with ``interrupt_before=["mes_commit"]``: a drafted work order waits,
  checkpointed, until a human supplies an approval token through ``approve_and_resume``.
- ``mes_commit`` calls ``create_maintenance_work_order`` on the MES MCP server, which
  independently enforces ``workorder:write`` RBAC, approval signature/binding and single use.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Any, Final, Protocol

from fastmcp import Client
from fastmcp.exceptions import ToolError
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from opentelemetry.trace import Span
from pydantic import BaseModel, SecretStr, ValidationError
from pydantic_core import to_jsonable_python

from factorymind.graph.router import InvalidModelOutput, ModelRouter, decide_route
from factorymind.graph.state import AgentState, checkpoint_serializer
from factorymind.guardrails.policy import (
    InputRejected,
    PromptInjectionDetected,
    TokenBudgetExceeded,
    sanitize_user_input,
    wrap_untrusted,
)
from factorymind.observability import RunOutcome, node_span, run_span, tool_span
from factorymind.observability.otel_setup import RBAC_DECISION, TOOL_ATTEMPTS, SpanKind
from factorymind.retrieval.hybrid_rag import HybridRetriever, RetrievalQuery
from factorymind.schemas.agents import RcaFinding, SopAnswer, WorkerName, WorkOrderDraft
from mcp_servers.schemas import AnomalyQuery, AnomalyReport, WorkOrderReceipt

COMMIT_NODE: Final = "mes_commit"
RECURSION_LIMIT: Final = 40
WORKERS: Final[tuple[WorkerName, ...]] = ("telemetry_rca", "sop_rag", "mes_dispatch")
_MACHINE_RE: Final = re.compile(r"\bCNC-\d{2}\b")

Update = dict[str, object]  # a partial AgentState update, validated by LangGraph on read


# ------------------------------------------------------------------------------- tool ports


class ToolCaller(Protocol):
    """Typed port to one MCP server: arguments and result are Pydantic models."""

    async def call[M: BaseModel](
        self, tool: str, param: str, arguments: BaseModel, output: type[M]
    ) -> M: ...


def _reveal(value: object) -> object:
    """Python-mode dump with secrets revealed, for the wire only (never logged/audited)."""
    if isinstance(value, SecretStr):
        return value.get_secret_value()
    if isinstance(value, Mapping):
        return {k: _reveal(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_reveal(v) for v in value]
    return value


_MCP_SCHEMA_ERROR: Final = "Invalid structured content returned by tool"


class MalformedToolPayload(Exception):  # noqa: N818 - domain name
    """A tool answered, but its payload does not match the declared output schema."""

    def __init__(self, tool: str, detail: str) -> None:
        super().__init__(f"malformed payload from {tool}: {detail}"[:500])
        self.tool = tool


class FastMCPToolCaller:
    """Calls tools through a FastMCP client: in-memory server in tests, HTTP+JWT in prod."""

    def __init__(self, client_factory: Callable[[], Client[Any]], server: str = "mcp") -> None:
        self._factory = client_factory
        self._server = server

    async def call[M: BaseModel](
        self, tool: str, param: str, arguments: BaseModel, output: type[M]
    ) -> M:
        payload = to_jsonable_python(_reveal(arguments.model_dump()))
        machine_id = getattr(arguments, "machine_id", None)
        with tool_span(
            tool=tool, server=self._server, machine_id=machine_id if machine_id else None
        ):
            try:
                async with self._factory() as client:
                    result = await client.call_tool(tool, {param: payload})
            except RuntimeError as exc:
                # The MCP client checks structured content against the tool's output schema
                # and raises a bare RuntimeError; surface it as a typed payload error.
                if str(exc).startswith(_MCP_SCHEMA_ERROR):
                    raise MalformedToolPayload(tool, str(exc)) from exc
                raise
            try:
                return output.model_validate(result.structured_content)
            except ValidationError as exc:
                raise MalformedToolPayload(tool, f"{exc.error_count()} error(s)") from exc


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Bounded retry for read-only telemetry calls. Mutating tools are never retried."""

    attempts: int = 3
    timeout_s: float = 5.0
    backoff_s: float = 0.2  # linear: attempt n waits n * backoff_s

    def __post_init__(self) -> None:
        if self.attempts < 1 or self.timeout_s <= 0 or self.backoff_s < 0:
            raise ValueError("invalid retry policy")


@dataclass(frozen=True, slots=True)
class WorkflowDeps:
    router: ModelRouter
    retriever: HybridRetriever
    telemetry: ToolCaller
    mes: ToolCaller
    retry: RetryPolicy = RetryPolicy()


class TelemetryUnavailable(Exception):  # noqa: N818 - domain name
    """Telemetry could not be read after the retry policy was exhausted."""

    def __init__(self, attempts: int, cause: Exception) -> None:
        super().__init__(f"telemetry unavailable after {attempts} attempt(s): {cause!r}"[:500])
        self.attempts = attempts


# ------------------------------------------------------------------------------------ nodes


def _span(node: str, state: AgentState, kind: SpanKind = "AGENT") -> AbstractContextManager[Span]:
    return node_span(
        node, kind=kind, machine_id=state.machine_id, handoff_count=state.handoff_count
    )


def _model_failure(exc: Exception) -> Update:
    if isinstance(exc, TokenBudgetExceeded):
        return {"terminated": "token_budget", "error": str(exc)[:500]}
    if isinstance(exc, InvalidModelOutput):
        return {
            "terminated": "invalid_model_output",
            "error": str(exc)[:500],
            "token_usage": exc.ledger,
        }
    raise exc


def _require_request(state: AgentState) -> str:
    if state.request is None:
        raise RuntimeError("node reached without a sanitized request")
    return state.request.text


class Nodes:
    def __init__(self, deps: WorkflowDeps) -> None:
        self.d = deps

    async def input_guard(self, state: AgentState) -> Update:
        with _span("input_guard", state, "CHAIN") as span:
            try:
                request = sanitize_user_input(state.raw_input)
            except PromptInjectionDetected as exc:
                span.set_attribute("guardrail.rule", exc.rule)
                return {"terminated": "prompt_injection", "error": str(exc)}
            except InputRejected as exc:
                return {"terminated": "input_rejected", "error": str(exc)[:500]}
            match = _MACHINE_RE.search(request.text)
            return {"request": request, "machine_id": match.group(0) if match else None}

    async def supervisor(self, state: AgentState) -> Update:
        with _span("supervisor", state, "CHAIN") as span:
            outcome = await decide_route(state, self.d.router)
            span.set_attribute("graph.next", outcome.next_step)
            update: Update = {
                "next_step": outcome.next_step,
                "route_rationale": outcome.rationale,
                "token_usage": outcome.ledger,
                "terminated": outcome.terminated,
            }
            if outcome.next_step in WORKERS:
                span.add_event(
                    "handoff",
                    {"to": outcome.next_step, "handoff_number": state.handoff_count + 1},
                )
                update["handoff_count"] = state.handoff_count + 1
                update["visits"] = (*state.visits, outcome.next_step)
            elif outcome.next_step == "finish":
                update["terminated"] = "completed"
            return update

    async def _detect_anomalies(self, machine_id: str | None) -> tuple[AnomalyReport, int]:
        """Read anomalies with bounded retries. Returns the report and the retries used.

        Timeouts and tool errors are retried; a malformed payload (``ValidationError``) is
        not, since asking again for the same bad data cannot help.
        """
        policy = self.d.retry
        for attempt in range(1, policy.attempts + 1):
            try:
                report = await asyncio.wait_for(
                    self.d.telemetry.call(
                        "detect_anomalies",
                        "query",
                        AnomalyQuery(machine_id=machine_id),
                        AnomalyReport,
                    ),
                    timeout=policy.timeout_s,
                )
            except (MalformedToolPayload, ValidationError) as exc:
                raise TelemetryUnavailable(attempt, exc) from exc
            except (TimeoutError, ToolError) as exc:
                if attempt == policy.attempts:
                    raise TelemetryUnavailable(attempt, exc) from exc
                await asyncio.sleep(policy.backoff_s * attempt)
            else:
                return report, attempt - 1
        raise AssertionError("unreachable")  # pragma: no cover

    async def telemetry_rca(self, state: AgentState) -> Update:
        with _span("telemetry_rca", state) as span:
            try:
                report, retries = await self._detect_anomalies(state.machine_id)
            except TelemetryUnavailable as exc:
                # Graceful degradation: no RCA (never fabricated); the supervisor continues
                # with the remaining workers and will not dispatch this one again.
                span.set_attribute(TOOL_ATTEMPTS, exc.attempts)
                span.set_attribute("worker.degraded", True)
                return {
                    "degraded": (*state.degraded, "telemetry_rca"),
                    "tool_retries": state.tool_retries + exc.attempts - 1,
                    "error": str(exc)[:500],
                }
            span.set_attribute(TOOL_ATTEMPTS, retries + 1)
            span.set_attribute("telemetry.findings", len(report.findings))
            try:
                rca, ledger = await self.d.router.structured(
                    task="rca",
                    agent="telemetry_rca",
                    ledger=state.token_usage,
                    system=(
                        "You are a CNC reliability engineer. From the anomaly findings, give "
                        "the most probable root cause, your confidence, the evidence, and the "
                        "SOP to follow. Use 'unknown' if the findings do not support a cause."
                    ),
                    user=wrap_untrusted("operator_request", _require_request(state))
                    + "\n\n"
                    + wrap_untrusted("anomaly_findings", report.model_dump_json()),
                    schema=RcaFinding,
                    max_tokens=800,
                )
            except (TokenBudgetExceeded, InvalidModelOutput) as exc:
                return _model_failure(exc)
            return {
                "anomaly_report": report,
                "rca": rca,
                "token_usage": ledger,
                "tool_retries": state.tool_retries + retries,
            }

    async def sop_rag(self, state: AgentState) -> Update:
        with _span("sop_rag", state) as span:
            query = RetrievalQuery(text=_require_request(state)[:1000], k=5)
            hits = await asyncio.to_thread(self.d.retriever.search, query)
            span.set_attribute("retrieval.hits", len(hits))
            excerpts = "\n\n".join(
                f"[{h.chunk.sop_id} | {h.chunk.section}]\n{h.chunk.text}" for h in hits
            )
            try:
                answer, ledger = await self.d.router.structured(
                    task="sop_synthesis",
                    agent="sop_rag",
                    ledger=state.token_usage,
                    system=(
                        "Answer the operator strictly from the SOP excerpts. Cite the SOP ids "
                        "you used. If the excerpts do not answer the question, say so."
                    ),
                    user=wrap_untrusted("operator_request", _require_request(state))
                    + "\n\n"
                    + wrap_untrusted("sop_excerpts", excerpts),
                    schema=SopAnswer,
                    max_tokens=1000,
                )
            except (TokenBudgetExceeded, InvalidModelOutput) as exc:
                return _model_failure(exc)
            retrieved = {h.chunk.sop_id for h in hits}
            uncited = set(answer.cited_sop_ids) - retrieved
            if uncited:  # grounding check: citations must come from what was retrieved
                return {
                    "terminated": "invalid_model_output",
                    "error": f"answer cites SOPs that were not retrieved: {sorted(uncited)}",
                    "token_usage": ledger,
                }
            return {"sop_hits": hits, "sop_answer": answer, "token_usage": ledger}

    async def mes_dispatch(self, state: AgentState) -> Update:
        with _span("mes_dispatch", state):
            context = [wrap_untrusted("operator_request", _require_request(state))]
            if state.rca is not None:
                context.append(wrap_untrusted("rca", state.rca.model_dump_json()))
            if state.sop_answer is not None:
                context.append(wrap_untrusted("sop_answer", state.sop_answer.model_dump_json()))
            try:
                draft, ledger = await self.d.router.structured(
                    task="draft_work_order",
                    agent="mes_dispatch",
                    ledger=state.token_usage,
                    system=(
                        "Draft one maintenance work order for the affected machine. Pick the "
                        "priority and work type the SOP calls for. A human approves it later."
                    ),
                    user="\n\n".join(context),
                    schema=WorkOrderDraft,
                    max_tokens=600,
                )
            except (TokenBudgetExceeded, InvalidModelOutput) as exc:
                return _model_failure(exc)
            if state.machine_id is not None and draft.machine_id != state.machine_id:
                return {
                    "terminated": "invalid_model_output",
                    "error": "draft targets a different machine than the request",
                    "token_usage": ledger,
                }
            return {"work_order_draft": draft, "token_usage": ledger}

    async def mes_commit(self, state: AgentState) -> Update:
        with _span(COMMIT_NODE, state, "CHAIN") as span:
            draft, token = state.work_order_draft, state.approval_token
            if draft is None:
                raise RuntimeError("mes_commit reached without a work-order draft")
            if token is None:
                span.set_attribute(RBAC_DECISION, "deny")
                return {"terminated": "approval_missing", "error": "no human approval token"}
            try:
                receipt = await self.d.mes.call(
                    "create_maintenance_work_order",
                    "request",
                    draft.to_request(token),
                    WorkOrderReceipt,
                )
            except (ToolError, ValidationError, MalformedToolPayload) as exc:
                span.set_attribute(RBAC_DECISION, "deny")
                return {
                    "terminated": "approval_denied",
                    "error": str(exc)[:500],
                    "approval_token": None,
                }
            span.set_attribute(RBAC_DECISION, "allow")
            return {
                "work_order_receipt": receipt,
                "approval_token": None,  # single-use: never left in later checkpoints
                "terminated": "completed",
            }

    async def circuit_breaker(self, state: AgentState) -> Update:
        with _span("circuit_breaker", state, "CHAIN") as span:
            span.set_attribute("graph.terminated", state.terminated or "")
            return {}


# ------------------------------------------------------------------------------------ graph


def _after_guard(state: AgentState) -> str:
    return END if state.terminated else "supervisor"


def _after_supervisor(state: AgentState) -> str:
    step = state.next_step
    if step is None or step == "finish":
        return END
    return step


def _after_worker(state: AgentState) -> str:
    return "circuit_breaker" if state.terminated else "supervisor"


def _after_dispatch(state: AgentState) -> str:
    return "circuit_breaker" if state.terminated else COMMIT_NODE


Graph = CompiledStateGraph[AgentState, None, AgentState, AgentState]


def build_workflow(deps: WorkflowDeps, checkpointer: BaseCheckpointSaver[Any]) -> Graph:
    nodes = Nodes(deps)
    g: StateGraph[AgentState, None, AgentState, AgentState] = StateGraph(AgentState)
    g.add_node("input_guard", nodes.input_guard)
    g.add_node("supervisor", nodes.supervisor)
    g.add_node("telemetry_rca", nodes.telemetry_rca)
    g.add_node("sop_rag", nodes.sop_rag)
    g.add_node("mes_dispatch", nodes.mes_dispatch)
    g.add_node(COMMIT_NODE, nodes.mes_commit)
    g.add_node("circuit_breaker", nodes.circuit_breaker)

    g.add_edge(START, "input_guard")
    g.add_conditional_edges("input_guard", _after_guard, ["supervisor", END])
    g.add_conditional_edges("supervisor", _after_supervisor, [*WORKERS, "circuit_breaker", END])
    g.add_conditional_edges("telemetry_rca", _after_worker, ["supervisor", "circuit_breaker"])
    g.add_conditional_edges("sop_rag", _after_worker, ["supervisor", "circuit_breaker"])
    g.add_conditional_edges("mes_dispatch", _after_dispatch, [COMMIT_NODE, "circuit_breaker"])
    g.add_edge(COMMIT_NODE, END)
    g.add_edge("circuit_breaker", END)
    return g.compile(checkpointer=checkpointer, interrupt_before=[COMMIT_NODE])


# ------------------------------------------------------------------------------ run helpers


def run_config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}


async def current_state(graph: Graph, thread_id: str) -> AgentState:
    snapshot = await graph.aget_state(run_config(thread_id))
    return AgentState.model_validate(snapshot.values)


async def awaiting_approval(graph: Graph, thread_id: str) -> bool:
    snapshot = await graph.aget_state(run_config(thread_id))
    return snapshot.next == (COMMIT_NODE,)


def record_outcome(outcome: RunOutcome, state: AgentState) -> AgentState:
    outcome.handoff_count = state.handoff_count
    outcome.visits = state.visits
    outcome.tokens_total = state.token_usage.total()
    outcome.terminated = state.terminated
    outcome.degraded = state.degraded
    return state


async def start_run(graph: Graph, thread_id: str, operator_text: str) -> AgentState:
    """Run until completion, a circuit break, or the human-approval interrupt (one trace)."""
    with run_span("run", thread_id) as outcome:
        await graph.ainvoke(AgentState(raw_input=operator_text), run_config(thread_id))
        return record_outcome(outcome, await current_state(graph, thread_id))


async def approve_and_resume(graph: Graph, thread_id: str, approval_token: SecretStr) -> AgentState:
    """Attach a human approval token to a paused run and let ``mes_commit`` execute."""
    if not await awaiting_approval(graph, thread_id):
        raise RuntimeError(f"thread {thread_id!r} is not awaiting work-order approval")
    config = run_config(thread_id)
    with run_span("resume", thread_id) as outcome:
        await graph.aupdate_state(config, {"approval_token": approval_token})
        await graph.ainvoke(None, config)
        return record_outcome(outcome, await current_state(graph, thread_id))


async def reject_pending(graph: Graph, thread_id: str) -> AgentState:
    """A human declined the drafted work order: end the paused thread without ``mes_commit``.

    The update is applied *as* the commit node, so the graph's next step becomes ``END`` and
    the MES tool is never called.
    """
    if not await awaiting_approval(graph, thread_id):
        raise RuntimeError(f"thread {thread_id!r} is not awaiting work-order approval")
    config = run_config(thread_id)
    with run_span("reject", thread_id) as outcome:
        await graph.aupdate_state(
            config,
            {"terminated": "approval_rejected", "error": "work order rejected by approver"},
            as_node=COMMIT_NODE,
        )
        return record_outcome(outcome, await current_state(graph, thread_id))


@asynccontextmanager
async def postgres_checkpointer(database_url: SecretStr) -> AsyncIterator[AsyncPostgresSaver]:
    """Postgres-backed checkpointer with the harness's strict serializer; tables ensured."""
    async with AsyncPostgresSaver.from_conn_string(
        database_url.get_secret_value(), serde=checkpoint_serializer()
    ) as saver:
        await saver.setup()
        yield saver
