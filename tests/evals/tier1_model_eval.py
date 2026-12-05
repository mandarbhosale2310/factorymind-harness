"""Tier 1 — model-level eval: supervisor routing and tool-argument schema accuracy.

Golden datasets live in ``tests/evals/golden/``:

- ``routing.jsonl``: operator request + run progress -> expected next step. *Hermetic*: guard
  cases go straight through ``decide_route``; model cases replay a recorded model reply through
  the real ``ModelRouter`` (parsing, validation, degraded-worker and budget guards). *Live*
  (``live`` param): the same dataset against ``FACTORYMIND_LIGHT_MODEL`` via litellm; skipped
  when the provider's credentials are not in the environment. Live threshold: 0.9 accuracy.
- ``tool_args.jsonl``: valid and invalid tool payloads -> accept/reject and the offending field.
  Plus: the arguments the workflow really sends must satisfy the MCP servers' advertised
  input schemas.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final, Literal

import jsonschema
import mcp.types as mt
import pytest
from deepeval.test_case import LLMTestCase
from fastmcp import Client, FastMCP
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import ToolResult
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from factorymind.config import HarnessSettings
from factorymind.graph.router import (
    ChatMessage,
    LiteLLMClient,
    LLMClient,
    LLMResult,
    ModelRouter,
    decide_route,
)
from factorymind.graph.state import AgentState, NextStep
from factorymind.graph.workflow import approve_and_resume, build_workflow, start_run
from factorymind.guardrails.policy import TokenLedger, sanitize_user_input
from factorymind.schemas.agents import (
    RcaFinding,
    RouteDecision,
    SopAnswer,
    TerminationReason,
    WorkerName,
    WorkOrderDraft,
)
from mcp_servers.schemas import AnomalyQuery, TelemetryQuery, WorkOrderRequest
from tests.backends import checkpointer_factory
from tests.evals.metrics import ChecklistMetric, ExactMatchMetric, checklist, evaluate
from tests.harness import LIGHT, REQUEST, Harness, approval, thread

pytestmark = pytest.mark.eval

GOLDEN = Path(__file__).parent / "golden"


class _Golden(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RoutingCase(_Golden):
    id: str
    request: str = Field(min_length=1)
    done: tuple[WorkerName, ...] = ()
    visits: tuple[WorkerName, ...] = ()
    degraded: tuple[WorkerName, ...] = ()
    tokens: dict[str, int] = Field(default_factory=dict)
    expected_next: NextStep
    expected_terminated: TerminationReason | None = None
    recorded_reply: str | None  # None: decided by a deterministic guard, no model call
    live: bool


class ToolArgCase(_Golden):
    id: str
    model: Literal[
        "AnomalyQuery", "TelemetryQuery", "WorkOrderRequest", "WorkOrderDraft", "RouteDecision"
    ]
    payload: dict[str, Any]
    valid: bool
    error_field: str | None = None  # "" = model-level validator


def _load[M: BaseModel](name: str, model: type[M]) -> list[M]:
    lines = (GOLDEN / name).read_text(encoding="utf-8").splitlines()
    return [model.model_validate_json(line) for line in lines if line.strip()]


ROUTING: Final = _load("routing.jsonl", RoutingCase)
TOOL_ARGS: Final = _load("tool_args.jsonl", ToolArgCase)

_RCA = RcaFinding(
    machine_id="CNC-02", probable_cause="bearing_wear", confidence=0.9, evidence="VIB-HI"
)
_SOP = SopAnswer(answer="Follow SOP-CNC-004.", cited_sop_ids=("SOP-CNC-004",))
_DRAFT = WorkOrderDraft(
    machine_id="CNC-02",
    title="Inspect spindle bearings",
    description="VIB-HI per SOP-CNC-004",
    priority="high",
    work_type="corrective",
)


def build_state(case: RoutingCase) -> AgentState:
    return AgentState(
        raw_input=case.request,
        request=sanitize_user_input(case.request),
        handoff_count=len(case.visits),
        visits=case.visits,
        degraded=case.degraded,
        token_usage=TokenLedger.model_validate(case.tokens),
        rca=_RCA if "telemetry_rca" in case.done else None,
        sop_answer=_SOP if "sop_rag" in case.done else None,
        work_order_draft=_DRAFT if "mes_dispatch" in case.done else None,
    )


class ReplayLLM:
    """Returns one recorded reply; fails the eval if a guard case reaches the model."""

    def __init__(self, reply: str | None) -> None:
        self.reply = reply
        self.calls = 0

    async def complete(
        self, *, model: str, messages: Sequence[ChatMessage], max_tokens: int
    ) -> LLMResult:
        self.calls += 1
        if self.reply is None:
            raise AssertionError("a deterministic guard case reached the model")
        return LLMResult(text=self.reply, model=model, prompt_tokens=40, completion_tokens=10)


def _outcome_label(next_step: str, terminated: str | None) -> str:
    return f"{next_step}/{terminated}" if terminated else next_step


def _expected_label(case: RoutingCase) -> str:
    return _outcome_label(case.expected_next, case.expected_terminated)


# =============================================================== routing: hermetic replay


@pytest.mark.parametrize("case", ROUTING, ids=lambda c: c.id)
async def test_supervisor_routing_golden(case: RoutingCase) -> None:
    llm = ReplayLLM(case.recorded_reply)
    router = ModelRouter(llm, light_model=LIGHT, frontier_model="unused/frontier")
    outcome = await decide_route(build_state(case), router)
    actual = _outcome_label(outcome.next_step, outcome.terminated)
    evaluate(
        "tier1_model",
        "supervisor_routing",
        case.id,
        LLMTestCase(
            input=case.request, actual_output=actual, expected_output=_expected_label(case)
        ),
        [ExactMatchMetric()],
    )
    assert llm.calls == (0 if case.recorded_reply is None else 1)


# ================================================================== routing: live model

LIVE_CASES: Final = [c for c in ROUTING if c.live]


def _live_client() -> tuple[LLMClient, str] | None:
    model = HarnessSettings().light_model
    if os.environ.get("FACTORYMIND_EVAL_LIVE", "").lower() in {"0", "false", "no"}:
        return None
    try:
        import litellm

        env = litellm.validate_environment(model=model)
    except Exception:  # unknown provider or litellm cannot inspect it: treat as unavailable
        return None
    if not env.get("keys_in_environment"):
        return None
    return LiteLLMClient(), model


async def test_supervisor_routing_live_model() -> None:
    client = _live_client()
    if client is None:
        pytest.skip("live Tier 1: no credentials for FACTORYMIND_LIGHT_MODEL in the environment")
    llm, model = client
    router = ModelRouter(llm, light_model=model, frontier_model=model)
    outcomes: dict[str, bool] = {}
    for case in LIVE_CASES:
        outcome = await decide_route(build_state(case), router)
        actual = _outcome_label(outcome.next_step, outcome.terminated)
        outcomes[case.id] = actual == _expected_label(case)
    evaluate(
        "tier1_model",
        "supervisor_routing_live",
        f"accuracy@{model}",
        LLMTestCase(
            input=f"{len(LIVE_CASES)} golden routing cases",
            actual_output=json.dumps(outcomes),
            metadata={"checks": outcomes},
        ),
        [ChecklistMetric(threshold=0.9)],  # score = routing accuracy
    )


# ============================================================== tool-argument schemas

_MODELS: Final[dict[str, type[BaseModel]]] = {
    "AnomalyQuery": AnomalyQuery,
    "TelemetryQuery": TelemetryQuery,
    "WorkOrderRequest": WorkOrderRequest,
    "WorkOrderDraft": WorkOrderDraft,
    "RouteDecision": RouteDecision,
}


@pytest.mark.parametrize("case", TOOL_ARGS, ids=lambda c: c.id)
def test_tool_argument_schema_golden(case: ToolArgCase) -> None:
    model = _MODELS[case.model]
    error_fields: list[str] = []
    try:
        model.model_validate_json(json.dumps(case.payload))
        accepted = True
    except ValidationError as exc:
        accepted = False
        error_fields = [".".join(str(p) for p in e["loc"]) for e in exc.errors()]
    checks = {"accept_reject_matches": accepted == case.valid}
    if not case.valid and case.error_field is not None:
        checks["error_on_expected_field"] = (
            case.error_field in error_fields if case.error_field else error_fields == [""]
        )
    checklist(
        "tier1_model",
        "tool_argument_schemas",
        case.id,
        checks,
        description=f"{case.model}: {json.dumps(case.payload)}",
    )


class ArgRecorder(Middleware):
    """Records the exact tool arguments that reach an MCP server."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        self.calls.append((context.message.name, dict(context.message.arguments or {})))
        return await call_next(context)


async def _input_schemas(server: FastMCP) -> dict[str, dict[str, Any]]:
    async with Client(server) as client:
        return {t.name: t.input_schema for t in await client.list_tools()}


async def test_workflow_tool_arguments_match_advertised_schemas(
    make_harness: Callable[..., Harness],
) -> None:
    telemetry_rec, mes_rec = ArgRecorder(), ArgRecorder()
    h = make_harness(telemetry_middleware=[telemetry_rec])
    h.mes_server.add_middleware(mes_rec)
    tid = thread()
    async with checkpointer_factory("hermetic")() as saver:
        graph = build_workflow(h.deps, saver)
        await start_run(graph, tid, REQUEST)
        final = await approve_and_resume(graph, tid, approval())

    schemas = await _input_schemas(h.telemetry_server) | await _input_schemas(h.mes_server)
    checks: dict[str, bool] = {"run_completed": final.terminated == "completed"}
    sent = telemetry_rec.calls + mes_rec.calls
    checks["tools_called"] = [name for name, _ in sent] == [
        "detect_anomalies",
        "create_maintenance_work_order",
    ]
    for name, args in sent:
        try:
            jsonschema.validate(args, schemas[name])
            checks[f"{name}_matches_input_schema"] = True
        except jsonschema.ValidationError:
            checks[f"{name}_matches_input_schema"] = False
    checklist(
        "tier1_model",
        "tool_argument_schemas",
        "workflow-live-arguments",
        checks,
        description="arguments sent by the workflow vs MCP inputSchema",
    )
