---
sop_id: SOP-CNC-005
title: Lockout/Tagout (LOTO) for CNC Machining Centers
revision: E
effective_date: 2026-01-01
machine_class: All CNC machining centers
owner: EHS (Environment, Health & Safety)
required_scopes: [machine:lockout]
safety_critical: true
requires_human_approval: true
related_alarms: [VIB-HI, TOOL-BRK, CLNT-LOW, SPDL-OVERTEMP]
---

# SOP-CNC-005 — Lockout/Tagout (LOTO) for CNC Machining Centers

> **Safety-critical procedure.** Only authorized and trained personnel may apply or remove a
> lockout. A digital agent may *request* a lockout (scope `machine:lockout`). The request
> carries out nothing until a qualified person approves it. Physical isolation is always
> done by a person.

## 1. Purpose
Control hazardous energy (electrical, pneumatic, hydraulic, stored mechanical and thermal)
during service and maintenance, so that a machine cannot start up unexpectedly.

## 2. Scope
Any work inside the machine envelope beyond normal operator tasks: bearing inspection,
spindle removal, pump or chiller service, way-cover removal, electrical cabinet work.
Horizontal machining centers use their own kit (`LOTO-CNC-03`) and placard set.

## 3. Safety / PPE
- Personal lock and tag for each authorized employee (one lock per person, one key).
- Safety glasses. Arc-rated PPE for electrical cabinet work, as per the electrical safety
  program.

## 4. Energy Sources (typical CNC VMC)
Vertical machining center cells use lockout kit `LOTO-CNC-04` (6 personal locks, 6 tags,
1 air-valve lockout, 1 breaker lockout). The kit number must match the placard on the machine.

| Source        | Isolation point                     | Verification                     |
|---------------|-------------------------------------|----------------------------------|
| Electrical    | Main disconnect (cabinet door)      | Try-start, then a voltage check at the load side |
| Pneumatic     | Main air ball valve + dump valve    | Gauge reads 0 bar                |
| Hydraulic     | Pump off + accumulator bleed        | Gauge reads 0 bar                |
| Gravity (Z-axis) | Lower Z to the stop or block the head | Visual check                  |
| Thermal       | Spindle / coolant cool-down         | Spindle temp < 40 °C             |

## 5. Procedure — Apply
1. **Prepare:** identify every energy source from the machine's energy control placard.
2. **Notify** the affected operators and the shift lead that the machine will be locked out.
   Record the request in the system (scope `machine:lockout`, with supervisor approval).
3. **Shut down** the normal way: end the cycle, then spindle stop, then controller power-down.
4. **Isolate** each energy source at its isolation point.
5. **Apply** a personal lock and a tag to each isolation point.
6. **Release stored energy:** bleed the air and hydraulics, lower or block the Z-axis, and let
   it cool down.
7. **Verify:** try to start from the controller, then check zero voltage, zero pressure and no
   motion.

## 6. Procedure — Remove
1. Check that tools and materials are cleared out, and the guards and covers are reinstalled.
2. Notify the affected employees. Make sure everyone is clear of the machine.
3. Each person removes **only their own** lock and tag.
4. Restore the energy, then run SOP-CNC-001 warm-up and the relevant acceptance check
   (e.g. SOP-CNC-004 vibration < 2.5 mm/s).
5. Close the lockout record in the system.

## 7. Prohibited
- Removing someone else's lock.
- Using the controller e-stop or a software interlock **in place of** energy isolation.
- Any automated or agent-initiated physical energization or de-energization without human
  confirmation.

## 8. Escalation
Any LOTO deviation or near-miss → stop work → EHS Manager right away.
