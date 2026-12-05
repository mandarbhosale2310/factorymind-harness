"""Unit tests for factorymind.graph.router (scripted LLM, no network)."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from factorymind.graph.router import (
    TASK_TIER,
    ChatMessage,
    InvalidModelOutput,
    ModelRouter,
    decide_route,
    estimate_tokens,
)
from factorymind.graph.state import AgentState
from factorymind.guardrails.policy import (
    TOKEN_BUDGETS,
    TokenBudgetExceeded,
    TokenLedger,
    sanitize_user_input,
)
from factorymind.schemas.agents import RouteDecision
from tests.fakes import ScriptedLLM, schema_title

LIGHT, FRONTIER = "light/test-small", "frontier/test-big"


def make_router(text: str) -> tuple[ModelRouter, ScriptedLLM]:
    llm = ScriptedLLM(lambda _m, _msgs: text)
    return ModelRouter(llm, light_model=LIGHT, frontier_model=FRONTIER), llm


def state(**kw: object) -> AgentState:
    base: dict[str, object] = {
        "raw_input": "CNC-02 VIB-HI, what now?",
        "request": sanitize_user_input("CNC-02 VIB-HI, what now?"),
    }
    return AgentState.model_validate(base | kw)


def test_task_tiers() -> None:
    router, _ = make_router("{}")
    assert TASK_TIER["rca"] == "frontier"
    assert TASK_TIER["sop_synthesis"] == "frontier"
    for task in ("triage", "route", "classify", "draft_work_order"):
        assert router.model_for(task) == LIGHT  # type: ignore[arg-type]
    assert router.model_for("rca") == FRONTIER


async def test_structured_parses_and_records_usage() -> None:
    router, llm = make_router('```json\n{"next": "sop_rag", "rationale": "need SOP"}\n```')
    decision, ledger = await router.structured(
        task="route",
        agent="supervisor",
        ledger=TokenLedger(),
        system="route",
        user="hello",
        schema=RouteDecision,
    )
    assert decision == RouteDecision(next="sop_rag", rationale="need SOP")
    assert ledger.supervisor == 70
    assert llm.models_used() == [LIGHT]
    assert schema_title(llm.calls[0].messages) == "RouteDecision"


@pytest.mark.parametrize(
    "bad",
    ['{"next": "lockout_machine", "rationale": "x"}', "sure, sop_rag!", '{"next": "sop_rag"}'],
)
async def test_invalid_output_is_an_error_not_coerced(bad: str) -> None:
    router, _ = make_router(bad)
    with pytest.raises(InvalidModelOutput) as exc:
        await router.structured(
            task="route",
            agent="supervisor",
            ledger=TokenLedger(),
            system="s",
            user="u",
            schema=RouteDecision,
        )
    assert exc.value.ledger.supervisor == 70  # tokens still accounted


async def test_budget_checked_before_call() -> None:
    router, llm = make_router('{"next": "finish", "rationale": "x"}')
    nearly_full = TokenLedger().add("supervisor", TOKEN_BUDGETS["supervisor"] - 10)
    with pytest.raises(TokenBudgetExceeded):
        await router.structured(
            task="route",
            agent="supervisor",
            ledger=nearly_full,
            system="s",
            user="u",
            schema=RouteDecision,
        )
    assert llm.calls == []


async def test_decide_route_guards_take_precedence_over_model() -> None:
    router, llm = make_router('{"next": "sop_rag", "rationale": "x"}')
    at_limit = state(handoff_count=5, visits=("sop_rag",) * 5)
    out = await decide_route(at_limit, router)
    assert (out.next_step, out.terminated) == ("circuit_breaker", "handoff_limit")

    spent = state(token_usage=TokenLedger(sop_rag=TOKEN_BUDGETS["sop_rag"]))
    out = await decide_route(spent, router)
    assert (out.next_step, out.terminated) == ("circuit_breaker", "token_budget")
    assert llm.calls == []  # the model was never consulted


async def test_decide_route_uses_light_model_and_wraps_request() -> None:
    captured: list[Sequence[ChatMessage]] = []

    def responder(_model: str, msgs: Sequence[ChatMessage]) -> str:
        captured.append(msgs)
        return '{"next": "telemetry_rca", "rationale": "need telemetry"}'

    llm = ScriptedLLM(responder)
    router = ModelRouter(llm, light_model=LIGHT, frontier_model=FRONTIER)
    out = await decide_route(state(), router)
    assert out.next_step == "telemetry_rca"
    assert out.terminated is None
    assert llm.models_used() == [LIGHT]
    assert "<<<UNTRUSTED_DATA label=operator_request>>>" in captured[0][1].content


async def test_decide_route_invalid_model_output_breaks_circuit() -> None:
    router, _ = make_router("not json")
    out = await decide_route(state(), router)
    assert (out.next_step, out.terminated) == ("circuit_breaker", "invalid_model_output")


def test_estimate_tokens_is_positive() -> None:
    assert estimate_tokens("") == 1
    assert estimate_tokens("a" * 400) == 101


async def test_degraded_worker_is_shown_as_unavailable() -> None:
    router, llm = make_router('{"next": "sop_rag", "rationale": "telemetry is down"}')
    s = state(degraded=("telemetry_rca",), handoff_count=1, visits=("telemetry_rca",))
    out = await decide_route(s, router)
    assert out.next_step == "sop_rag"
    user = llm.calls[0].messages[1].content
    assert "- telemetry_rca: unavailable (degraded, do not retry)" in user


async def test_reselecting_a_degraded_worker_fails_closed() -> None:
    router, _ = make_router('{"next": "telemetry_rca", "rationale": "try again"}')
    s = state(degraded=("telemetry_rca",), handoff_count=1, visits=("telemetry_rca",))
    out = await decide_route(s, router)
    assert (out.next_step, out.terminated) == ("circuit_breaker", "tool_error")


async def test_llm_span_records_model_and_tokens(spans: InMemorySpanExporter) -> None:
    router, _ = make_router('{"next": "sop_rag", "rationale": "need SOP"}')
    await router.structured(
        task="route",
        agent="supervisor",
        ledger=TokenLedger(),
        system="route",
        user="hello",
        schema=RouteDecision,
    )
    (span,) = spans.get_finished_spans()
    attrs = span.attributes or {}
    assert span.name == "llm.route"
    assert attrs["openinference.span.kind"] == "LLM"
    assert attrs["llm.model_name"] == LIGHT
    assert (attrs["llm.token_count.prompt"], attrs["llm.token_count.completion"]) == (50, 20)
    assert attrs["llm.token_count.total"] == 70
    assert "hello" not in str(dict(attrs))  # prompts are never recorded
