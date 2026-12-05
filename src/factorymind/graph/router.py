"""Model routing (litellm) and the supervisor's routing decision.

Lightweight work (triage, routing, classification, drafting) goes to a small, cheap model;
complex reasoning (root-cause analysis, SOP synthesis) goes to a frontier model. Every call:

1. is checked against the calling agent's token budget *before* it is made,
2. has its actual usage recorded in the ``TokenLedger``,
3. has its output parsed into a Pydantic model; a validation failure is raised, never coerced.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from factorymind.graph.state import AgentState, NextStep
from factorymind.guardrails.policy import (
    UNTRUSTED_DATA_NOTICE,
    AgentName,
    TokenBudgetExceeded,
    TokenLedger,
    check_budget,
    wrap_untrusted,
)
from factorymind.observability import llm_span
from factorymind.schemas.agents import RouteDecision, TerminationReason

Task = Literal["triage", "route", "classify", "draft_work_order", "rca", "sop_synthesis"]
ModelTier = Literal["light", "frontier"]

TASK_TIER: Final[Mapping[Task, ModelTier]] = {
    "triage": "light",
    "route": "light",
    "classify": "light",
    "draft_work_order": "light",
    "rca": "frontier",
    "sop_synthesis": "frontier",
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ChatMessage(_Strict):
    role: Literal["system", "user"]
    content: str = Field(min_length=1)


class LLMResult(_Strict):
    text: str
    model: str
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMClient(Protocol):
    async def complete(
        self, *, model: str, messages: Sequence[ChatMessage], max_tokens: int
    ) -> LLMResult: ...


class LiteLLMClient:
    """Production client: any provider litellm supports, selected by model id."""

    async def complete(
        self, *, model: str, messages: Sequence[ChatMessage], max_tokens: int
    ) -> LLMResult:
        import litellm  # heavy import: only when a real model is called

        response = await litellm.acompletion(
            model=model,
            messages=[m.model_dump() for m in messages],
            max_tokens=max_tokens,
            temperature=0,
        )
        usage = response.usage
        return LLMResult(
            text=str(response.choices[0].message.content or ""),
            model=str(response.model or model),
            prompt_tokens=int(usage.prompt_tokens),
            completion_tokens=int(usage.completion_tokens),
        )


class InvalidModelOutput(Exception):  # noqa: N818 - domain name
    """Model output did not validate against the expected schema."""

    def __init__(self, task: Task, ledger: TokenLedger, detail: str) -> None:
        super().__init__(f"invalid {task} output: {detail}")
        self.task = task
        self.ledger = ledger


_FENCE_RE: Final = re.compile(r"^```(?:json)?\s*\n(.*)\n```\s*$", re.DOTALL)


def _unfence(text: str) -> str:
    """Remove one surrounding Markdown code fence. The JSON itself is never altered."""
    stripped = text.strip()
    match = _FENCE_RE.match(stripped)
    return match.group(1) if match else stripped


def estimate_tokens(text: str) -> int:
    """Conservative pre-call estimate (~4 chars/token, rounded up)."""
    return len(text) // 4 + 1


class ModelRouter:
    def __init__(self, client: LLMClient, *, light_model: str, frontier_model: str) -> None:
        self._client = client
        self._models: Mapping[ModelTier, str] = {"light": light_model, "frontier": frontier_model}

    def model_for(self, task: Task) -> str:
        return self._models[TASK_TIER[task]]

    async def structured[M: BaseModel](
        self,
        *,
        task: Task,
        agent: AgentName,
        ledger: TokenLedger,
        system: str,
        user: str,
        schema: type[M],
        max_tokens: int = 512,
    ) -> tuple[M, TokenLedger]:
        """Call the tier's model and parse its JSON into ``schema``.

        Raises ``TokenBudgetExceeded`` before calling if the budget cannot cover the call,
        and ``InvalidModelOutput`` (carrying the updated ledger) if parsing fails.
        """
        model = self.model_for(task)
        instructions = (
            f"{system}\n\n{UNTRUSTED_DATA_NOTICE}\n\nRespond with one JSON object only, "
            f"matching this JSON schema:\n{json.dumps(schema.model_json_schema())}"
        )
        messages = (
            ChatMessage(role="system", content=instructions),
            ChatMessage(role="user", content=user),
        )
        check_budget(ledger, agent, estimate_tokens(instructions + user) + max_tokens)
        with llm_span(task=task, tier=TASK_TIER[task], model=model, agent=agent) as usage:
            result = await self._client.complete(
                model=model, messages=messages, max_tokens=max_tokens
            )
            usage.model = result.model
            usage.prompt_tokens = result.prompt_tokens
            usage.completion_tokens = result.completion_tokens
        ledger = ledger.add(agent, result.total_tokens)
        try:
            return schema.model_validate_json(_unfence(result.text)), ledger
        except ValidationError as exc:
            raise InvalidModelOutput(task, ledger, f"{exc.error_count()} error(s)") from exc


# ---------------------------------------------------------------------- supervisor routing


class SupervisorOutcome(_Strict):
    next_step: NextStep
    terminated: TerminationReason | None = None
    rationale: str = Field(min_length=1, max_length=500)
    ledger: TokenLedger


_SUPERVISOR_SYSTEM: Final = (
    "You are the supervisor of a CNC maintenance agent team. Choose the next worker:\n"
    "- telemetry_rca: scan machine telemetry for anomalies and find the root cause.\n"
    "- sop_rag: look up standard operating procedures, part numbers and safety steps.\n"
    "- mes_dispatch: draft a maintenance work order (a human must approve it).\n"
    "- finish: the request is fully answered.\n"
    "Do not repeat a worker whose result is already available."
)


def _progress(state: AgentState) -> str:
    done = {
        "telemetry_rca": state.rca is not None,
        "sop_rag": state.sop_answer is not None,
        "mes_dispatch": state.work_order_draft is not None,
    }
    lines = [
        f"- {name}: "
        + (
            "unavailable (degraded, do not retry)"
            if name in state.degraded
            else ("done" if ok else "not run")
        )
        for name, ok in done.items()
    ]
    lines.append(f"- handoffs used: {state.handoff_count}/{state.max_handoffs}")
    return "\n".join(lines)


async def decide_route(state: AgentState, router: ModelRouter) -> SupervisorOutcome:
    """Deterministic guards first; only then ask the light model."""
    ledger = state.token_usage
    if state.handoff_count >= state.max_handoffs:
        return SupervisorOutcome(
            next_step="circuit_breaker",
            terminated="handoff_limit",
            rationale=f"handoff limit {state.max_handoffs} reached",
            ledger=ledger,
        )
    exhausted = ledger.exhausted()
    if exhausted:
        return SupervisorOutcome(
            next_step="circuit_breaker",
            terminated="token_budget",
            rationale=f"token budget exhausted: {', '.join(exhausted)}",
            ledger=ledger,
        )
    if state.request is None:
        raise RuntimeError("supervisor reached without a sanitized request")

    user = (
        wrap_untrusted("operator_request", state.request.text)
        + f"\n\nProgress so far:\n{_progress(state)}"
    )
    try:
        decision, ledger = await router.structured(
            task="route",
            agent="supervisor",
            ledger=ledger,
            system=_SUPERVISOR_SYSTEM,
            user=user,
            schema=RouteDecision,
            max_tokens=200,
        )
    except TokenBudgetExceeded as exc:
        return SupervisorOutcome(
            next_step="circuit_breaker",
            terminated="token_budget",
            rationale=str(exc)[:500],
            ledger=ledger,
        )
    except InvalidModelOutput as exc:
        return SupervisorOutcome(
            next_step="circuit_breaker",
            terminated="invalid_model_output",
            rationale=str(exc)[:500],
            ledger=exc.ledger,
        )
    if decision.next in state.degraded:  # fail closed: never re-dispatch a degraded worker
        return SupervisorOutcome(
            next_step="circuit_breaker",
            terminated="tool_error",
            rationale=f"model re-selected degraded worker {decision.next}",
            ledger=ledger,
        )
    return SupervisorOutcome(next_step=decision.next, rationale=decision.rationale, ledger=ledger)
