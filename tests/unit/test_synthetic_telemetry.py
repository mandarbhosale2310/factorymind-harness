from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from data.synthetic_telemetry import (
    COOLANT_FLOW_ALARM_LPM,
    SPINDLE_LOAD_BREAKAGE_PCT,
    SPINDLE_TEMP_ALARM_C,
    VIBRATION_ALARM_MM_S,
    TelemetryReading,
    generate_readings,
    main,
)


def _by_machine(readings: list[TelemetryReading]) -> dict[str, list[TelemetryReading]]:
    out: dict[str, list[TelemetryReading]] = {}
    for r in readings:
        out.setdefault(r.machine_id, []).append(r)
    return out


@pytest.fixture(scope="module")
def series() -> dict[str, list[TelemetryReading]]:
    return _by_machine(list(generate_readings(n_machines=5, hours=1, interval_s=10, seed=7)))


def test_deterministic_for_same_seed() -> None:
    a = list(generate_readings(n_machines=3, hours=0.25, seed=1))
    b = list(generate_readings(n_machines=3, hours=0.25, seed=1))
    c = list(generate_readings(n_machines=3, hours=0.25, seed=2))
    assert a == b
    assert a != c


def test_row_count_and_time_order() -> None:
    rows = list(generate_readings(n_machines=4, hours=0.5, interval_s=30, seed=0))
    assert len(rows) == 4 * 60
    timestamps = [r.timestamp for r in rows]
    assert timestamps == sorted(timestamps)
    assert all(r.timestamp.tzinfo is not None for r in rows)


def test_normal_machine_stays_normal(series: dict[str, list[TelemetryReading]]) -> None:
    normal = series["CNC-01"]
    assert all(r.anomaly_label == "normal" for r in normal)
    assert all(r.alarm_code is None for r in normal)


def test_bearing_wear_signature(series: dict[str, list[TelemetryReading]]) -> None:
    rows = series["CNC-02"]
    assert rows[0].anomaly_label == "normal"
    assert rows[-1].anomaly_label == "bearing_wear"
    assert rows[-1].vibration_mm_s > VIBRATION_ALARM_MM_S
    assert rows[-1].alarm_code == "VIB-HI"


def test_coolant_failure_signature(series: dict[str, list[TelemetryReading]]) -> None:
    last = series["CNC-03"][-1]
    assert last.anomaly_label == "coolant_failure"
    assert last.coolant_flow_lpm < COOLANT_FLOW_ALARM_LPM
    assert last.alarm_code == "CLNT-LOW"


def test_tool_breakage_signature(series: dict[str, list[TelemetryReading]]) -> None:
    rows = series["CNC-04"]
    broken = [r for r in rows if r.anomaly_label == "tool_breakage"]
    assert broken
    assert broken[0].spindle_load_pct > SPINDLE_LOAD_BREAKAGE_PCT
    assert all(r.alarm_code == "TOOL-BRK" for r in broken)
    assert broken[-1].spindle_rpm == 0.0
    assert broken[-1].feed_rate_mm_min == 0.0


def test_thermal_drift_signature(series: dict[str, list[TelemetryReading]]) -> None:
    last = series["CNC-05"][-1]
    assert last.anomaly_label == "thermal_drift"
    assert last.spindle_temp_c > SPINDLE_TEMP_ALARM_C
    assert last.alarm_code == "SPDL-OVERTEMP"


def test_no_alarms_before_onset(series: dict[str, list[TelemetryReading]]) -> None:
    for rows in series.values():
        assert all(r.alarm_code is None for r in rows if r.anomaly_label == "normal")


def test_schema_rejects_extra_and_out_of_bounds() -> None:
    good = next(generate_readings(n_machines=1, hours=0.01, seed=0)).model_dump()
    with pytest.raises(ValidationError):
        TelemetryReading.model_validate({**good, "unexpected": 1})
    with pytest.raises(ValidationError):
        TelemetryReading.model_validate({**good, "vibration_mm_s": -1.0})
    with pytest.raises(ValidationError):
        TelemetryReading.model_validate({**good, "timestamp": datetime(2026, 1, 1)})  # naive


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="n_machines"):
        next(generate_readings(n_machines=0))
    with pytest.raises(ValueError, match="timezone"):
        next(generate_readings(start=datetime(2026, 1, 1)))  # naive


def test_cli_writes_valid_jsonl_and_csv(tmp_path: Path) -> None:
    jsonl = tmp_path / "t.jsonl"
    assert main(["--machines", "2", "--hours", "0.1", "--out", str(jsonl)]) == 0
    lines = jsonl.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 * 36
    for line in lines:
        TelemetryReading.model_validate(json.loads(line))

    csv_path = tmp_path / "t.csv"
    assert main(["--machines", "1", "--hours", "0.1", "--out", str(csv_path)]) == 0
    assert csv_path.read_text(encoding="utf-8").startswith("machine_id,timestamp,")


def test_default_start_is_utc() -> None:
    first = next(generate_readings(n_machines=1, hours=0.01))
    assert first.timestamp == datetime(2026, 1, 1, tzinfo=UTC)
