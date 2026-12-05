"""Read-only telemetry MCP server over the synthetic CNC dataset in ``data/out/``.

Tools (both READ — no plant or record state is changed, so no ``@requires_scopes``):
- ``get_machine_telemetry``: time-windowed raw readings for one machine.
- ``detect_anomalies``: threshold-based findings using the SOP ground-truth thresholds.

Detection uses only sensor values, never the generator's ``anomaly_label`` ground truth.

Run (stdio):  uv run python -m mcp_servers.telemetry_mcp
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from opentelemetry import trace
from pydantic import AwareDatetime, ValidationError

from data.synthetic_telemetry import (
    COOLANT_FLOW_ALARM_LPM,
    COOLANT_TEMP_ALARM_C,
    SPINDLE_LOAD_BREAKAGE_PCT,
    SPINDLE_TEMP_ALARM_C,
    SPINDLE_TEMP_WARN_C,
    VIBRATION_ALARM_MM_S,
    VIBRATION_WARN_MM_S,
    AlarmCode,
    TelemetryReading,
)
from mcp_servers.schemas import (
    AnomalyFinding,
    AnomalyQuery,
    AnomalyReport,
    FaultCause,
    Severity,
    Signal,
    TelemetryQuery,
    TelemetryWindow,
)
from mcp_servers.settings import McpSettings

_tracer = trace.get_tracer("factorymind.mcp.telemetry")


@dataclass(frozen=True, slots=True)
class DetectionRule:
    signal: Signal
    severity: Severity
    direction: Literal["above", "below"]
    threshold: float
    alarm_code: AlarmCode | None
    cause: FaultCause
    sop_id: str

    def breached(self, value: float) -> bool:
        return value > self.threshold if self.direction == "above" else value < self.threshold


# Alarm rules precede their warning counterparts: a sample is reported at its worst severity.
RULES: tuple[DetectionRule, ...] = (
    DetectionRule(
        "vibration_mm_s",
        "alarm",
        "above",
        VIBRATION_ALARM_MM_S,
        "VIB-HI",
        "bearing_wear",
        "SOP-CNC-004",
    ),
    DetectionRule(
        "vibration_mm_s",
        "warning",
        "above",
        VIBRATION_WARN_MM_S,
        None,
        "bearing_wear",
        "SOP-CNC-004",
    ),
    DetectionRule(
        "spindle_temp_c",
        "alarm",
        "above",
        SPINDLE_TEMP_ALARM_C,
        "SPDL-OVERTEMP",
        "thermal_drift",
        "SOP-CNC-001",
    ),
    DetectionRule(
        "spindle_temp_c",
        "warning",
        "above",
        SPINDLE_TEMP_WARN_C,
        None,
        "thermal_drift",
        "SOP-CNC-001",
    ),
    DetectionRule(
        "coolant_flow_lpm",
        "alarm",
        "below",
        COOLANT_FLOW_ALARM_LPM,
        "CLNT-LOW",
        "coolant_failure",
        "SOP-CNC-003",
    ),
    DetectionRule(
        "coolant_temp_c",
        "alarm",
        "above",
        COOLANT_TEMP_ALARM_C,
        "CLNT-LOW",
        "coolant_failure",
        "SOP-CNC-003",
    ),
    DetectionRule(
        "spindle_load_pct",
        "alarm",
        "above",
        SPINDLE_LOAD_BREAKAGE_PCT,
        "TOOL-BRK",
        "tool_breakage",
        "SOP-CNC-002",
    ),
)


def detect(readings: Iterable[TelemetryReading]) -> tuple[AnomalyFinding, ...]:
    """Pure threshold detection, grouped per (machine, signal, severity)."""
    groups: dict[tuple[str, Signal, Severity], list[tuple[TelemetryReading, float]]] = {}
    rules: dict[tuple[str, Signal, Severity], DetectionRule] = {}
    for r in readings:
        flagged: set[Signal] = set()
        for rule in RULES:
            if rule.signal in flagged:
                continue
            value = float(getattr(r, rule.signal))
            if rule.breached(value):
                flagged.add(rule.signal)
                key = (r.machine_id, rule.signal, rule.severity)
                groups.setdefault(key, []).append((r, value))
                rules[key] = rule

    findings: list[AnomalyFinding] = []
    for key, hits in groups.items():
        rule = rules[key]
        values = [v for _, v in hits]
        findings.append(
            AnomalyFinding(
                machine_id=key[0],
                signal=rule.signal,
                severity=rule.severity,
                threshold=rule.threshold,
                peak_value=max(values) if rule.direction == "above" else min(values),
                sample_count=len(hits),
                first_seen=min(h.timestamp for h, _ in hits),
                last_seen=max(h.timestamp for h, _ in hits),
                suspected_cause=rule.cause,
                alarm_code=rule.alarm_code,
                sop_id=rule.sop_id,
            )
        )
    severity_rank = {"alarm": 0, "warning": 1}
    findings.sort(key=lambda f: (f.machine_id, severity_rank[f.severity], f.first_seen))
    return tuple(findings)


class TelemetryStore:
    """Lazily loads and validates the JSONL dataset; read-only after load."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._by_machine: dict[str, tuple[TelemetryReading, ...]] | None = None

    def _load(self) -> dict[str, tuple[TelemetryReading, ...]]:
        with self._lock:
            if self._by_machine is None:
                if not self._path.is_file():
                    raise ToolError(
                        "telemetry dataset not found; generate it with "
                        "`uv run python data/synthetic_telemetry.py`"
                    )
                grouped: dict[str, list[TelemetryReading]] = {}
                with self._path.open(encoding="utf-8") as fh:
                    for lineno, line in enumerate(fh, start=1):
                        if not line.strip():
                            continue
                        try:
                            reading = TelemetryReading.model_validate_json(line)
                        except ValidationError as exc:
                            raise ToolError(f"invalid telemetry record at line {lineno}") from exc
                        grouped.setdefault(reading.machine_id, []).append(reading)
                self._by_machine = {
                    m: tuple(sorted(rs, key=lambda r: r.timestamp)) for m, rs in grouped.items()
                }
            return self._by_machine

    def machine_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._load()))

    def readings(
        self, machine_id: str, start: AwareDatetime | None, end: AwareDatetime | None
    ) -> Sequence[TelemetryReading]:
        data = self._load()
        if machine_id not in data:
            raise ToolError(f"unknown machine_id {machine_id!r}")
        return [
            r
            for r in data[machine_id]
            if (start is None or r.timestamp >= start) and (end is None or r.timestamp < end)
        ]


def build_telemetry_server(store: TelemetryStore) -> FastMCP:
    mcp = FastMCP("factorymind-telemetry")

    @mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
    async def get_machine_telemetry(query: TelemetryQuery) -> TelemetryWindow:
        """Return CNC telemetry readings for one machine in [start, end), oldest first."""
        with _tracer.start_as_current_span("mcp.tool.get_machine_telemetry") as span:
            span.set_attribute("tool.name", "get_machine_telemetry")
            span.set_attribute("machine_id", query.machine_id)
            rows = store.readings(query.machine_id, query.start, query.end)
            window = tuple(rows[: query.limit])
            return TelemetryWindow(
                machine_id=query.machine_id,
                readings=window,
                count=len(window),
                truncated=len(rows) > query.limit,
            )

    @mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
    async def detect_anomalies(query: AnomalyQuery) -> AnomalyReport:
        """Flag threshold breaches (per SOP-CNC-001..004) for one machine or all machines."""
        with _tracer.start_as_current_span("mcp.tool.detect_anomalies") as span:
            span.set_attribute("tool.name", "detect_anomalies")
            span.set_attribute("machine_id", query.machine_id or "*all*")
            machines = (query.machine_id,) if query.machine_id else store.machine_ids()
            rows = [r for m in machines for r in store.readings(m, query.start, query.end)]
            return AnomalyReport(
                machines_scanned=machines,
                readings_scanned=len(rows),
                findings=detect(rows),
            )

    return mcp


def main() -> None:
    build_telemetry_server(TelemetryStore(McpSettings().telemetry_path)).run()


if __name__ == "__main__":
    main()
