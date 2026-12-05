---
sop_id: SOP-CNC-002
title: Tool Change, Offset Verification and Tool Breakage Response
revision: D
effective_date: 2026-01-01
machine_class: 3-axis / 5-axis vertical machining center
owner: Manufacturing Engineering
required_scopes: [workorder:write]
safety_critical: false
related_alarms: [TOOL-BRK]
---

# SOP-CNC-002 — Tool Change, Offset Verification and Tool Breakage Response

## 1. Purpose
Make sure cutting tools are changed, measured and offset correctly, and set out the response
to a detected tool breakage.

## 2. Scope
All CNC machining centers with automatic tool changers (ATC) and spindle-load monitoring.

## 3. Safety / PPE
- Cut-resistant gloves when handling cutting tools.
- Safety glasses.
- Machine in **feed hold** with the spindle stopped before any manual intervention in the work
  envelope.

## 4. Prerequisites
- The replacement tool has been preset, and its length and diameter are recorded.
- The tool life counter for the pocket has been reviewed.

## 5. Procedure — Planned Tool Change
1. Replace the tool when `tool_wear_pct` ≥ 85% or when the tool-life counter expires,
   whichever comes first.
2. Put the machine in feed hold and stop the spindle. Change the tool in the designated pocket.
3. Enter the preset length and diameter offsets. Confirm the values against the presetter
   label.
4. Run a tool-length probe check. The deviation from the preset must be ≤ 0.01 mm.
5. Reset the tool-life counter. The telemetry `tool_wear_pct` returns to its baseline.
6. Run the first-off part and inspect the critical features before releasing the job.

## 6. Tool Breakage Detection
The controller and the telemetry pipeline flag a probable breakage when:
- **spindle load** goes above **110%** (`spindle_load_pct > 110`) during a cut, **and/or**
- the load drops sharply to near-zero while feed is commanded, followed by alarm
  **`TOOL-BRK`**.

## 7. Procedure — Tool Breakage Response
1. The controller goes to feed hold automatically. Confirm that spindle rpm and feed rate are 0.
2. Do **not** reset the alarm and restart. Inspect the tool, the part and the fixture.
3. Remove broken tool fragments with the spindle stopped and the doors open under feed hold.
   Use LOTO (SOP-CNC-005) if you need to reach into the machine beyond arm's length.
4. Quarantine the part in progress and tag it for MRB review.
5. Check the spindle runout (≤ 5 µm TIR) before you put a new tool in. A heavy breakage can
   damage the spindle taper.
6. Raise a work order that records the tool ID, the part number and the root-cause hypothesis
   (chip packing, wrong feeds/speeds, worn tool, material hard spot). This requires the
   `workorder:write` scope.

## 8. Acceptance Criteria
- Tool length deviation ≤ 0.01 mm.
- Spindle runout ≤ 5 µm TIR after any breakage.
- First-off part conforms.

## 9. Escalation
Operator → Shift Lead → Process Engineer. Repeat breakages on the same operation within 24 h
require a process review before the job runs again.
