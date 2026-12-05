---
sop_id: SOP-CNC-001
title: Spindle Warm-Up and Thermal Stability Check
revision: C
effective_date: 2026-01-01
machine_class: 3-axis / 5-axis vertical machining center
owner: Manufacturing Engineering
required_scopes: []
safety_critical: false
related_alarms: [SPDL-OVERTEMP]
---

# SOP-CNC-001 — Spindle Warm-Up and Thermal Stability Check

## 1. Purpose
Bring the spindle to stable operating temperature before production cutting. This keeps
dimensions accurate and lets the operator catch abnormal spindle heating (thermal drift)
early.

## 2. Scope
All CNC machining centers (CNC-01 to CNC-NN). Required at shift start, after any idle period
longer than 4 hours, and after spindle maintenance.

## 3. Safety / PPE
- Safety glasses and hearing protection.
- Doors closed and interlocked during the warm-up cycle.
- Never override the door interlock to watch the spindle.

## 4. Prerequisites
- Way lube and spindle lubrication levels are within the sight-glass marks.
- Coolant flow is at least 18 L/min (see SOP-CNC-003).
- No active alarms on the controller.

## 5. Procedure
1. Load warm-up program `O9000` in MDI/memory mode.
2. Run the staged warm-up: 10 min at 2,000 rpm → 10 min at 5,000 rpm → 10 min at 8,000 rpm.
3. At the end of each stage, record spindle temperature (`spindle_temp_c`) and vibration
   (`vibration_mm_s`) from the HMI or the telemetry dashboard.
4. Confirm that spindle temperature has stabilized: less than 1.5 °C change over the last 5
   minutes of the 8,000 rpm stage.
5. Run a probe cycle on the reference artifact. Confirm the thermal growth compensation is
   within ±5 µm.

## 6. Acceptance Criteria
| Parameter            | Nominal     | Warning     | Alarm / Stop |
|----------------------|-------------|-------------|--------------|
| Spindle temperature  | 38–45 °C    | > 60 °C     | > 70 °C (`SPDL-OVERTEMP`) |
| Vibration (RMS)      | < 2.5 mm/s  | > 4.5 mm/s  | > 7.1 mm/s   |

## 7. Thermal Drift Response
- **Spindle temp > 60 °C (warning):** reduce the spindle override to 70%, check coolant flow
  and the spindle chiller, and notify the shift lead.
- **Spindle temp > 70 °C (`SPDL-OVERTEMP`):** stop the cycle (feed hold, then spindle stop).
  Do not restart. Raise a maintenance work order with priority **High**. A work order requires
  the `workorder:write` scope.
- A steady temperature rise with normal coolant flow points to a failing spindle chiller or
  bearing preload problem. Escalate to Maintenance.

## 8. Escalation
Shift Lead → Maintenance Supervisor → Manufacturing Engineering (if the problem comes back
within 7 days).
