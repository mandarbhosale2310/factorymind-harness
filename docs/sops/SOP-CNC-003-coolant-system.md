---
sop_id: SOP-CNC-003
title: Coolant System Checks and Low-Flow Troubleshooting
revision: B
effective_date: 2026-01-01
machine_class: CNC machining centers with flood / through-spindle coolant
owner: Maintenance
required_scopes: [workorder:write, machine:setpoint:write]
safety_critical: false
related_alarms: [CLNT-LOW]
---

# SOP-CNC-003 — Coolant System Checks and Low-Flow Troubleshooting

## 1. Purpose
Keep coolant flow, temperature and concentration within limits, and diagnose coolant failures
before they cause thermal damage to the spindle or the workpiece.

## 2. Scope
All CNC machining centers with flood and/or through-spindle coolant (TSC).

## 3. Safety / PPE
- Nitrile gloves and safety glasses. Coolant is a skin and eye irritant.
- Clean up spills right away. A wet floor is a slip hazard.
- Isolate the coolant pump electrically (SOP-CNC-005) before opening the pump housing or
  cleaning the sump.

## 4. Operating Limits
| Parameter                      | Nominal       | Alarm                          |
|--------------------------------|---------------|--------------------------------|
| Coolant flow (`coolant_flow_lpm`) | 18–22 L/min | < 12 L/min (`CLNT-LOW`)        |
| Coolant temperature (`coolant_temp_c`) | 22–28 °C | > 35 °C (`CLNT-LOW`)       |
| Concentration (refractometer)  | 6–8 %         | < 5 % or > 10 %                |

## 5. Procedure — Daily Check
1. Check the sump level and top up with premix as needed.
2. Measure concentration with the refractometer and record it.
3. Confirm that flow on the HMI/telemetry is 18–22 L/min with the pump running.
4. Inspect nozzles for blockage and correct aim.

## 6. Procedure — Low-Flow / `CLNT-LOW` Response
1. Put the machine in feed hold and let the spindle stop. **Do not continue cutting without
   coolant.**
2. Check the sump level. A low level is the most common cause.
3. Check the chip filter and the pump inlet strainer. Clean them if blocked (pump isolated per
   SOP-CNC-005).
4. Check for leaks at the hose fittings and the TSC rotary union.
5. If flow is falling **while coolant temperature and spindle temperature rise together**,
   treat it as a coolant system failure (pump wear or chiller fault). Raise a **High** priority
   work order (`workorder:write`).
6. Changing the coolant pressure or flow setpoints requires `machine:setpoint:write` **and**
   supervisor approval. Never raise pump pressure to make up for a blocked filter.

## 7. Acceptance Criteria
- Flow ≥ 18 L/min sustained for 5 minutes after the restart.
- Coolant temperature < 30 °C.
- No active `CLNT-LOW` alarm.

## 8. Escalation
Operator → Maintenance Technician → Maintenance Supervisor (if the pump or chiller needs
replacing).
