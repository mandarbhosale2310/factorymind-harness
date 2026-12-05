"""Strict Pydantic v2 input/output models for the MCP tool servers."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, SecretStr, model_validator

from data.synthetic_telemetry import AlarmCode, TelemetryReading

MachineId = Annotated[str, Field(pattern=r"^CNC-\d{2}$")]
SopId = Annotated[str, Field(pattern=r"^SOP-CNC-\d{3}$")]

Signal = Literal[
    "vibration_mm_s", "spindle_temp_c", "coolant_flow_lpm", "coolant_temp_c", "spindle_load_pct"
]
Severity = Literal["warning", "alarm"]
FaultCause = Literal["bearing_wear", "coolant_failure", "tool_breakage", "thermal_drift"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _TimeWindow(_Strict):
    start: AwareDatetime | None = None
    end: AwareDatetime | None = None

    @model_validator(mode="after")
    def _start_before_end(self) -> Self:
        if self.start is not None and self.end is not None and self.start >= self.end:
            raise ValueError("start must be before end")
        return self


# --- telemetry_mcp -------------------------------------------------------------------------


class TelemetryQuery(_TimeWindow):
    machine_id: MachineId
    limit: int = Field(default=500, ge=1, le=5000)


class TelemetryWindow(_Strict):
    machine_id: MachineId
    readings: tuple[TelemetryReading, ...]
    count: int = Field(ge=0)
    truncated: bool


class AnomalyQuery(_TimeWindow):
    machine_id: MachineId | None = None  # None scans every machine


class AnomalyFinding(_Strict):
    machine_id: MachineId
    signal: Signal
    severity: Severity
    threshold: float
    peak_value: float
    sample_count: int = Field(ge=1)
    first_seen: AwareDatetime
    last_seen: AwareDatetime
    suspected_cause: FaultCause
    alarm_code: AlarmCode | None  # None for warning-level findings
    sop_id: SopId


class AnomalyReport(_Strict):
    machines_scanned: tuple[MachineId, ...]
    readings_scanned: int = Field(ge=0)
    findings: tuple[AnomalyFinding, ...]


# --- mes_dispatch_mcp ----------------------------------------------------------------------

WorkOrderPriority = Literal["low", "medium", "high", "critical"]
WorkOrderType = Literal["inspection", "corrective", "preventive"]


class WorkOrderRequest(_Strict):
    machine_id: MachineId
    title: str = Field(min_length=5, max_length=120)
    description: str = Field(min_length=1, max_length=2000)
    priority: WorkOrderPriority
    work_type: WorkOrderType
    sop_id: SopId | None = None
    related_alarm_code: AlarmCode | None = None
    approval_token: SecretStr = Field(min_length=1, max_length=4096)


class WorkOrderReceipt(_Strict):
    work_order_id: str = Field(pattern=r"^WO-\d{6}$")
    machine_id: MachineId
    title: str
    priority: WorkOrderPriority
    work_type: WorkOrderType
    status: Literal["open"]
    created_by: str
    approved_by: str
    created_at: AwareDatetime
