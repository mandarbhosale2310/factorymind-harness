"""The LangGraph state schema and its checkpoint serializer.

``AgentState`` is a strict, frozen Pydantic model: nodes never mutate it, they return partial
updates. The handoff ceiling is enforced twice: the supervisor routes to the circuit breaker
*before* the limit is crossed, and the model rejects any state that crosses it.
"""

from __future__ import annotations

from typing import Final, Literal, Self

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from data.synthetic_telemetry import TelemetryReading
from factorymind.guardrails.policy import MAX_HANDOFFS, SanitizedInput, TokenLedger
from factorymind.retrieval.hybrid_rag import RetrievedChunk, SopChunk
from factorymind.schemas.agents import (
    RcaFinding,
    RouteTarget,
    SopAnswer,
    TerminationReason,
    WorkerName,
    WorkOrderDraft,
)
from mcp_servers.schemas import AnomalyFinding, AnomalyReport, MachineId, WorkOrderReceipt

NextStep = RouteTarget | Literal["circuit_breaker"]


class AgentState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    # --- request ---------------------------------------------------------------------------
    raw_input: str = Field(min_length=1, max_length=20_000)  # untrusted; never sent to a model
    request: SanitizedInput | None = None  # set by input_guard
    machine_id: MachineId | None = None

    # --- routing / governance ----------------------------------------------------------------
    next_step: NextStep | None = None
    route_rationale: str | None = Field(default=None, max_length=500)  # why next_step was chosen
    handoff_count: int = Field(default=0, ge=0, le=MAX_HANDOFFS)
    max_handoffs: int = Field(default=MAX_HANDOFFS, ge=1, le=MAX_HANDOFFS)
    visits: tuple[WorkerName, ...] = ()
    # Workers whose tools failed after retries; the run continues without their output.
    degraded: tuple[WorkerName, ...] = ()
    tool_retries: int = Field(default=0, ge=0)
    token_usage: TokenLedger = TokenLedger()
    terminated: TerminationReason | None = None
    error: str | None = Field(default=None, max_length=500)

    # --- agent outputs -----------------------------------------------------------------------
    anomaly_report: AnomalyReport | None = None
    rca: RcaFinding | None = None
    sop_hits: tuple[RetrievedChunk, ...] = ()
    sop_answer: SopAnswer | None = None
    work_order_draft: WorkOrderDraft | None = None
    # Supplied by a human at the mes_commit interrupt; single-use, <= 1 h TTL, cleared after use.
    approval_token: SecretStr | None = None
    work_order_receipt: WorkOrderReceipt | None = None

    @model_validator(mode="after")
    def _within_handoff_ceiling(self) -> Self:
        if self.handoff_count > self.max_handoffs:
            raise ValueError(
                f"handoff_count {self.handoff_count} exceeds max_handoffs {self.max_handoffs}"
            )
        if len(self.visits) != self.handoff_count:
            raise ValueError("visits must record exactly one entry per handoff")
        return self


#: Every non-builtin type that may appear inside a checkpointed state value.
CHECKPOINT_TYPES: Final[tuple[type, ...]] = (
    AgentState,
    SanitizedInput,
    TokenLedger,
    AnomalyReport,
    AnomalyFinding,
    TelemetryReading,
    RcaFinding,
    RetrievedChunk,
    SopChunk,
    SopAnswer,
    WorkOrderDraft,
    WorkOrderReceipt,
    SecretStr,
)


def checkpoint_serializer() -> JsonPlusSerializer:
    """Serializer that only revives the harness's own state types (strict allowlist)."""
    return JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES)
