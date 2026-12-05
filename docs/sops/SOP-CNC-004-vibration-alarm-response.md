---
sop_id: SOP-CNC-004
title: Spindle Vibration Alarm Response and Bearing Wear Assessment
revision: C
effective_date: 2026-01-01
machine_class: CNC machining centers with spindle vibration monitoring
owner: Reliability Engineering
required_scopes: [workorder:write, machine:lockout]
safety_critical: true
related_alarms: [VIB-HI]
---

# SOP-CNC-004 — Spindle Vibration Alarm Response and Bearing Wear Assessment

## 1. Purpose
Set the response to high spindle vibration, and tell progressive bearing wear apart from
transient causes (imbalanced tooling, chatter, loose workholding).

## 2. Scope
All CNC machining centers that report `vibration_mm_s` (RMS velocity, 10–1000 Hz).

## 3. Safety / PPE
- Hearing protection and safety glasses.
- Never touch a rotating spindle or tool holder.
- Bearing inspection or spindle removal requires Lockout/Tagout (SOP-CNC-005).

## 4. Vibration Severity Zones (ISO 10816-3 style, machine-specific)
| Zone | RMS velocity       | Meaning                     | Action                    |
|------|--------------------|-----------------------------|---------------------------|
| A    | < 2.5 mm/s         | Good                        | None                      |
| B    | 2.5–4.5 mm/s       | Acceptable                  | Monitor the trend         |
| C    | 4.5–7.1 mm/s       | **Warning**: restricted operation | Investigate this shift |
| D    | > 7.1 mm/s (`VIB-HI`) | **Alarm**: damage likely | Stop, then LOTO and inspect |

## 5. Diagnosis
1. **Sudden step change** right after a tool change → most likely an imbalanced or badly seated
   tool holder. Re-seat or replace the holder, then re-check.
2. **Only during particular cuts** → chatter. Adjust feeds/speeds (process change, see the
   process engineer).
3. **Gradual, accelerating rise over hours or days** with the same tooling, often with a slight
   rise in spindle temperature → **progressive bearing wear**. This is the failure mode the
   predictive maintenance agent tracks.

## 6. Procedure — Warning Zone C (4.5–7.1 mm/s)
1. Check the tool holder seating and balance, and the workholding.
2. Look at the vibration trend for the last 24 h. If the rise is gradual, raise a **Medium**
   priority predictive maintenance work order (`workorder:write`).
3. Increase monitoring. Notify the shift lead.

## 7. Procedure — Alarm Zone D / `VIB-HI` (> 7.1 mm/s)
1. Feed hold, then spindle stop. Do not restart the cycle.
2. Request a machine lockout. This requires the `machine:lockout` scope **and** human
   (supervisor) approval, and follows SOP-CNC-005.
3. Raise a **High** priority work order for a spindle bearing inspection
   (`workorder:write`). Attach the vibration and temperature trend.
4. The machine stays out of service until Maintenance clears it and a vibration check
   reads < 2.5 mm/s at 8,000 rpm.
5. High-speed spindle variants (> 15,000 rpm) use C4-clearance bearings (`BRG-7208-C4`).
   Check the spindle nameplate before you order any bearing replacement.

## 8. Escalation
Operator → Shift Lead → Reliability Engineer → Maintenance Supervisor. If a spindle has to be
replaced, notify Production Planning about the capacity impact.

## 9. Spare Parts (standard 8,000–12,000 rpm spindle)
| Part number   | Description                                              | Qty per spindle |
|---------------|----------------------------------------------------------|-----------------|
| `BRG-7208-C3` | Angular-contact spindle bearing, 40 mm bore, C3 clearance, matched pair | 2 |
| `SEAL-7208-L` | Labyrinth seal, front spindle nose                       | 1               |
| `GRS-KLB-15`  | High-speed spindle bearing grease, 15 g cartridge        | 1               |

Always replace bearings as a matched pair. Do not mix clearance classes in one spindle.
