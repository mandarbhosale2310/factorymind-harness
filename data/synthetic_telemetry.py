"""Synthetic CNC telemetry generator for factorymind-harness.

Produces deterministic (seeded) per-machine time series with injected fault scenarios whose
signatures and alarm thresholds match the SOPs in ``docs/sops/``:

- ``bearing_wear``    vibration ramps past VIBRATION_ALARM_MM_S          (SOP-CNC-004)
- ``coolant_failure`` coolant flow collapses, coolant/spindle temps rise  (SOP-CNC-003)
- ``tool_breakage``   spindle-load spike, then feed hold with alarm       (SOP-CNC-002)
- ``thermal_drift``   spindle temperature climbs past SPINDLE_TEMP_ALARM_C (SOP-CNC-001)

Machines are assigned scenarios round-robin: CNC-01 normal, CNC-02 bearing_wear, CNC-03
coolant_failure, CNC-04 tool_breakage, CNC-05 thermal_drift, CNC-06 normal, ...

Usage:
    uv run python data/synthetic_telemetry.py --machines 5 --hours 8 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Iterable, Iterator, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

AnomalyLabel = Literal[
    "normal", "bearing_wear", "coolant_failure", "tool_breakage", "thermal_drift"
]
AlarmCode = Literal["VIB-HI", "CLNT-LOW", "SPDL-OVERTEMP", "TOOL-BRK"]

SCENARIOS: tuple[AnomalyLabel, ...] = (
    "normal",
    "bearing_wear",
    "coolant_failure",
    "tool_breakage",
    "thermal_drift",
)

# --- Thresholds: ground truth shared with docs/sops/*.md. Change both together. ---
VIBRATION_WARN_MM_S = 4.5
VIBRATION_ALARM_MM_S = 7.1
COOLANT_FLOW_ALARM_LPM = 12.0
COOLANT_TEMP_ALARM_C = 35.0
SPINDLE_TEMP_WARN_C = 60.0
SPINDLE_TEMP_ALARM_C = 70.0
SPINDLE_LOAD_BREAKAGE_PCT = 110.0

# --- Nominal operating baselines ---
BASE_SPINDLE_RPM = 8000.0
BASE_SPINDLE_LOAD_PCT = 45.0
BASE_SPINDLE_TEMP_C = 40.0
BASE_VIBRATION_MM_S = 1.8
BASE_COOLANT_TEMP_C = 24.0
BASE_COOLANT_FLOW_LPM = 20.0
BASE_FEED_RATE_MM_MIN = 1200.0

DEFAULT_START = datetime(2026, 1, 1, tzinfo=UTC)
DEFAULT_OUT = Path(__file__).parent / "out" / "telemetry.jsonl"


class TelemetryReading(BaseModel):
    """One telemetry sample from one CNC machine."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    machine_id: str = Field(pattern=r"^CNC-\d{2}$")
    timestamp: AwareDatetime
    spindle_rpm: float = Field(ge=0, le=24_000)
    spindle_load_pct: float = Field(ge=0, le=150)
    spindle_temp_c: float = Field(ge=-10, le=150)
    vibration_mm_s: float = Field(ge=0, le=50)
    coolant_temp_c: float = Field(ge=-10, le=100)
    coolant_flow_lpm: float = Field(ge=0, le=60)
    feed_rate_mm_min: float = Field(ge=0, le=20_000)
    tool_id: str = Field(pattern=r"^T\d{2}$")
    tool_wear_pct: float = Field(ge=0, le=100)
    alarm_code: AlarmCode | None = None
    anomaly_label: AnomalyLabel


class MachineProfile(BaseModel):
    """Scenario assignment for one machine. ``onset_step`` is None for normal machines."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    machine_id: str = Field(pattern=r"^CNC-\d{2}$")
    scenario: AnomalyLabel
    onset_step: int | None = Field(default=None, ge=0)
    tool_id: str = Field(pattern=r"^T\d{2}$")
    initial_tool_wear_pct: float = Field(ge=0, le=100)


def build_profiles(n_machines: int, n_steps: int, rng: np.random.Generator) -> list[MachineProfile]:
    """Assign scenarios round-robin; anomaly onset falls in the 30-60% window of the run."""
    lo = int(n_steps * 0.3)
    hi = max(int(n_steps * 0.6), lo + 1)
    profiles: list[MachineProfile] = []
    for i in range(n_machines):
        scenario = SCENARIOS[i % len(SCENARIOS)]
        onset = None if scenario == "normal" else int(rng.integers(lo, hi))
        profiles.append(
            MachineProfile(
                machine_id=f"CNC-{i + 1:02d}",
                scenario=scenario,
                onset_step=onset,
                tool_id=f"T{(i % 12) + 1:02d}",
                initial_tool_wear_pct=round(float(rng.uniform(5.0, 30.0)), 2),
            )
        )
    return profiles


def _alarm_for(
    vibration: float, flow: float, coolant_temp: float, spindle_temp: float, broken: bool
) -> AlarmCode | None:
    """Single highest-priority alarm for a sample."""
    if broken:
        return "TOOL-BRK"
    if spindle_temp > SPINDLE_TEMP_ALARM_C:
        return "SPDL-OVERTEMP"
    if flow < COOLANT_FLOW_ALARM_LPM or coolant_temp > COOLANT_TEMP_ALARM_C:
        return "CLNT-LOW"
    if vibration > VIBRATION_ALARM_MM_S:
        return "VIB-HI"
    return None


def _sample(
    profile: MachineProfile,
    step: int,
    n_steps: int,
    timestamp: datetime,
    rng: np.random.Generator,
) -> TelemetryReading:
    noise = rng.normal(0.0, 1.0, size=7)
    rpm = BASE_SPINDLE_RPM + 50.0 * noise[0]
    load = BASE_SPINDLE_LOAD_PCT + 3.0 * noise[1]
    spindle_temp = BASE_SPINDLE_TEMP_C + 0.5 * noise[2]
    vibration = abs(BASE_VIBRATION_MM_S + 0.15 * noise[3])
    coolant_temp = BASE_COOLANT_TEMP_C + 0.3 * noise[4]
    flow = BASE_COOLANT_FLOW_LPM + 0.5 * noise[5]
    feed = BASE_FEED_RATE_MM_MIN + 20.0 * noise[6]
    wear = profile.initial_tool_wear_pct + 20.0 * step / max(n_steps, 1)
    broken = False

    onset = profile.onset_step
    active = onset is not None and step >= onset
    if onset is not None and active:
        span = max(n_steps - 1 - onset, 1)
        p = min((step - onset) / span, 1.0)  # fault progression 0 -> 1

        match profile.scenario:
            case "bearing_wear":
                vibration += (VIBRATION_ALARM_MM_S * 1.4 - BASE_VIBRATION_MM_S) * p**1.5
                spindle_temp += 8.0 * p
            case "coolant_failure":
                flow = BASE_COOLANT_FLOW_LPM * (1.0 - 0.85 * p) + 0.3 * noise[5]
                coolant_temp += 18.0 * p
                spindle_temp += 15.0 * p
            case "tool_breakage":
                if step - onset < 2:
                    load = 125.0 + 3.0 * noise[1]  # breakage spike
                    vibration += 6.0
                else:  # controller feed hold after breakage
                    rpm, load, feed = 0.0, abs(noise[1]), 0.0
                    vibration = abs(0.3 + 0.05 * noise[3])
                broken = True
                wear = 100.0
            case "thermal_drift":
                spindle_temp += (SPINDLE_TEMP_ALARM_C + 5.0 - BASE_SPINDLE_TEMP_C) * p
                vibration += 0.5 * p
            case "normal":
                pass

    vibration = float(np.clip(vibration, 0.0, 50.0))
    flow = float(np.clip(flow, 0.0, 60.0))
    load = float(np.clip(load, 0.0, 150.0))
    wear = float(np.clip(wear, 0.0, 100.0))

    return TelemetryReading(
        machine_id=profile.machine_id,
        timestamp=timestamp,
        spindle_rpm=round(float(max(rpm, 0.0)), 1),
        spindle_load_pct=round(load, 2),
        spindle_temp_c=round(float(spindle_temp), 2),
        vibration_mm_s=round(vibration, 3),
        coolant_temp_c=round(float(coolant_temp), 2),
        coolant_flow_lpm=round(flow, 2),
        feed_rate_mm_min=round(float(max(feed, 0.0)), 1),
        tool_id=profile.tool_id,
        tool_wear_pct=round(wear, 2),
        alarm_code=_alarm_for(vibration, flow, coolant_temp, spindle_temp, broken),
        anomaly_label=profile.scenario if active else "normal",
    )


def generate_readings(
    *,
    n_machines: int = 5,
    hours: float = 8.0,
    interval_s: int = 10,
    seed: int = 42,
    start: datetime = DEFAULT_START,
) -> Iterator[TelemetryReading]:
    """Yield time-ordered readings for all machines. Same arguments -> identical output."""
    if n_machines < 1:
        raise ValueError("n_machines must be >= 1")
    if interval_s < 1:
        raise ValueError("interval_s must be >= 1")
    if start.tzinfo is None:
        raise ValueError("start must be timezone-aware")
    n_steps = int(hours * 3600 / interval_s)
    if n_steps < 1:
        raise ValueError("hours/interval_s produce zero samples")

    rng = np.random.default_rng(seed)
    profiles = build_profiles(n_machines, n_steps, rng)
    for step in range(n_steps):
        ts = start + timedelta(seconds=step * interval_s)
        for profile in profiles:
            yield _sample(profile, step, n_steps, ts, rng)


def write_jsonl(readings: Iterable[TelemetryReading], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for r in readings:
            fh.write(r.model_dump_json() + "\n")
            count += 1
    return count


def write_csv(readings: Iterable[TelemetryReading], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(TelemetryReading.model_fields))
        writer.writeheader()
        for r in readings:
            writer.writerow(r.model_dump(mode="json"))
            count += 1
    return count


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--machines", type=int, default=5)
    parser.add_argument("--hours", type=float, default=8.0)
    parser.add_argument("--interval-s", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--start",
        type=datetime.fromisoformat,
        default=DEFAULT_START,
        help="ISO-8601 start time with offset, e.g. 2026-01-01T00:00:00+00:00",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=".jsonl or .csv")
    args = parser.parse_args(argv)

    readings = generate_readings(
        n_machines=args.machines,
        hours=args.hours,
        interval_s=args.interval_s,
        seed=args.seed,
        start=args.start,
    )
    out: Path = args.out
    writer = write_csv if out.suffix.lower() == ".csv" else write_jsonl
    n = writer(readings, out)
    print(f"wrote {n} readings for {args.machines} machines -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
