"""Typed agent inputs/outputs exchanged through the LangGraph state."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from data.synthetic_telemetry import AlarmCode
from mcp_servers.schemas import (
    FaultCause,
    MachineId,
    WorkOrderPriority,
    WorkOrderRequest,
    WorkOrderType,
)

SopId = Annotated[str, Field(pattern=r"^SOP-CNC-\d{3}$")]

WorkerName = Literal["telemetry_rca", "sop_rag", "mes_dispatch"]
RouteTarget = Literal["telemetry_rca", "sop_rag", "mes_dispatch", "finish"]
TerminationReason = Literal[
    "completed",
    "handoff_limit",
    "token_budget",
    "prompt_injection",
    "input_rejected",
    "approval_missing",
    "approval_denied",  # the MES rejected the approval token (forged, replayed, misbound)
    "approval_rejected",  # a human approver declined the drafted work order
    "invalid_model_output",
    "tool_error",
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RouteDecision(_Strict):
    """Supervisor's (light model) choice of the next worker."""

    next: RouteTarget
    rationale: str = Field(min_length=1, max_length=500)


class RcaFinding(_Strict):
    """Root-cause analysis produced by the frontier model from anomaly findings."""

    machine_id: MachineId
    probable_cause: FaultCause | Literal["unknown"]
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str = Field(min_length=1, max_length=2000)
    recommended_sop_id: SopId | None = None


class SopAnswer(_Strict):
    """SOP-grounded answer; every claim must cite at least one retrieved SOP."""

    answer: str = Field(min_length=1, max_length=4000)
    cited_sop_ids: tuple[SopId, ...] = Field(min_length=1)


class WorkOrderDraft(_Strict):
    """A work order prepared by the MES dispatch agent. Carries no approval: a human adds it."""

    machine_id: MachineId
    title: str = Field(min_length=5, max_length=120)
    description: str = Field(min_length=1, max_length=2000)
    priority: WorkOrderPriority
    work_type: WorkOrderType
    sop_id: SopId | None = None
    related_alarm_code: AlarmCode | None = None

    def to_request(self, approval_token: SecretStr) -> WorkOrderRequest:
        return WorkOrderRequest(
            **self.model_dump(),
            approval_token=approval_token,
        )
