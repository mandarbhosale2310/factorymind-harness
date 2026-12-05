"""Unit tests for factorymind.graph.state, factorymind.schemas.agents and config."""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from factorymind.config import HarnessSettings
from factorymind.graph.state import CHECKPOINT_TYPES, AgentState, checkpoint_serializer
from factorymind.guardrails.policy import MAX_HANDOFFS, TokenLedger, sanitize_user_input
from factorymind.schemas.agents import RouteDecision, SopAnswer, WorkOrderDraft

DRAFT = WorkOrderDraft(
    machine_id="CNC-02",
    title="Inspect spindle bearings",
    description="VIB-HI sustained; SOP-CNC-004 section 7.",
    priority="high",
    work_type="corrective",
    sop_id="SOP-CNC-004",
    related_alarm_code="VIB-HI",
)


def test_defaults_and_ceiling() -> None:
    s = AgentState(raw_input="status CNC-01")
    assert s.handoff_count == 0
    assert s.max_handoffs == MAX_HANDOFFS == 5
    with pytest.raises(ValidationError):
        AgentState(raw_input="x", max_handoffs=6)
    with pytest.raises(ValidationError):
        AgentState(raw_input="x", max_handoffs=0)


def test_handoff_count_cannot_exceed_max() -> None:
    ok = AgentState(raw_input="x", max_handoffs=2, handoff_count=2, visits=("sop_rag",) * 2)
    assert ok.handoff_count == 2
    with pytest.raises(ValidationError, match="exceeds max_handoffs"):
        AgentState(raw_input="x", max_handoffs=2, handoff_count=3, visits=("sop_rag",) * 3)
    with pytest.raises(ValidationError):
        AgentState(raw_input="x", handoff_count=6, visits=("sop_rag",) * 6)
    with pytest.raises(ValidationError, match="one entry per handoff"):
        AgentState(raw_input="x", handoff_count=1)


def test_state_is_strict_and_frozen() -> None:
    with pytest.raises(ValidationError):
        AgentState.model_validate({"raw_input": "x", "is_admin": True})
    with pytest.raises(ValidationError):
        AgentState(raw_input="x", machine_id="MILL-1")
    with pytest.raises(ValidationError):
        AgentState(raw_input="x", next_step="lockout_machine")  # type: ignore[arg-type]
    s = AgentState(raw_input="x")
    with pytest.raises(ValidationError):
        s.handoff_count = 1  # type: ignore[misc]


def test_approval_token_is_masked() -> None:
    s = AgentState(raw_input="x", approval_token=SecretStr("payload.signature"))
    assert "payload.signature" not in repr(s)
    assert "payload.signature" not in s.model_dump_json()


def test_checkpoint_serializer_round_trips_full_state() -> None:
    s = AgentState(
        raw_input="CNC-02 VIB-HI",
        request=sanitize_user_input("CNC-02 VIB-HI"),
        machine_id="CNC-02",
        handoff_count=1,
        visits=("mes_dispatch",),
        token_usage=TokenLedger(mes_dispatch=120),
        work_order_draft=DRAFT,
        approval_token=SecretStr("payload.signature"),
    )
    serde = checkpoint_serializer()
    back = serde.loads_typed(serde.dumps_typed(s))
    assert back == s
    assert back.approval_token.get_secret_value() == "payload.signature"
    assert AgentState in CHECKPOINT_TYPES


def test_agent_io_models_are_strict() -> None:
    with pytest.raises(ValidationError):
        RouteDecision.model_validate({"next": "lockout", "rationale": "x"})
    with pytest.raises(ValidationError):
        SopAnswer(answer="x", cited_sop_ids=())  # must cite something
    with pytest.raises(ValidationError):
        WorkOrderDraft.model_validate({**DRAFT.model_dump(), "approval_token": "x"})


def test_draft_to_request_attaches_token() -> None:
    req = DRAFT.to_request(SecretStr("t.s"))
    assert req.approval_token.get_secret_value() == "t.s"
    assert req.machine_id == DRAFT.machine_id


def test_settings_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FACTORYMIND_MAX_HANDOFFS", "9")
    with pytest.raises(ValidationError):
        HarnessSettings(_env_file=None)  # type: ignore[call-arg]
    monkeypatch.setenv("FACTORYMIND_MAX_HANDOFFS", "3")
    settings = HarnessSettings(_env_file=None)  # type: ignore[call-arg]
    assert settings.max_handoffs == 3
    assert "factorymind:factorymind" not in repr(settings)  # DSN password masked
