"""Deterministic stand-in models for the Command Center's demo mode.

``DemoLLMClient`` implements ``LLMClient`` without any network or provider credentials. It
reads the structured-output schema the router asked for and the untrusted-data blocks in the
prompt (anomaly findings, SOP excerpts, RCA), and answers with JSON that the harness then
validates exactly as it would a real model's output. Nothing here bypasses a guardrail: token
budgets, the handoff ceiling, SOP citation grounding and the HITL interrupt all still apply.

It is a demo device, not a model: it never invents a cause the telemetry does not show and
only cites SOPs that were actually retrieved.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import ValidationError

from factorymind.graph.router import ChatMessage, LLMResult
from factorymind.schemas.agents import RcaFinding
from factorymind.streaming.scenarios import RUNAWAY_MARKER
from mcp_servers.schemas import AnomalyFinding, AnomalyReport, FaultCause

_SCHEMA_MARKER: Final = "matching this JSON schema:\n"
_BLOCK_RE: Final = re.compile(
    r"<<<UNTRUSTED_DATA label=([a-z0-9_]+)>>>\n(.*?)\n<<<END_UNTRUSTED_DATA label=\1>>>",
    re.DOTALL,
)
_MACHINE_RE: Final = re.compile(r"\bCNC-\d{2}\b")
_EXCERPT_SOP_RE: Final = re.compile(r"^\[(SOP-CNC-\d{3}) \|", re.MULTILINE)

#: What the SOP corpus prescribes per fault (SOP-CNC-001..004); used for drafted orders.
_CAUSE_PLAYBOOK: Final[Mapping[FaultCause, tuple[str, str, str]]] = {
    # cause: (work-order title, description, alarm code)
    "tool_breakage": (
        "Tool breakage response and spindle runout check",
        "TOOL-BRK: spindle load exceeded 110%. Per SOP-CNC-002 remove fragments under feed "
        "hold, quarantine the part for MRB, verify spindle runout <= 5 um TIR before re-tooling.",
        "TOOL-BRK",
    ),
    "bearing_wear": (
        "Inspect spindle bearings",
        "VIB-HI per SOP-CNC-004; inspect and replace the BRG-7208-C3 matched pair if worn.",
        "VIB-HI",
    ),
    "coolant_failure": (
        "Restore coolant flow",
        "CLNT-LOW per SOP-CNC-003; check pump, filters and lines before resuming cutting.",
        "CLNT-LOW",
    ),
    "thermal_drift": (
        "Investigate spindle thermal drift",
        "SPDL-OVERTEMP per SOP-CNC-001; check spindle chiller and lubrication.",
        "SPDL-OVERTEMP",
    ),
}
_WORKERS: Final = ("telemetry_rca", "sop_rag", "mes_dispatch")


def _blocks(text: str) -> dict[str, str]:
    return {m.group(1): m.group(2) for m in _BLOCK_RE.finditer(text)}


def _schema_title(system: str) -> str:
    if _SCHEMA_MARKER not in system:
        raise ValueError("demo model expects a structured-output request")
    schema = json.loads(system.split(_SCHEMA_MARKER, 1)[1])
    return str(schema["title"])


def _machine(text: str) -> str | None:
    match = _MACHINE_RE.search(text)
    return match.group(0) if match else None


_RATIONALE: Final[Mapping[str, str]] = {
    "telemetry_rca": "need the machine's sensor data and a root cause first",
    "sop_rag": "need the standard operating procedure for this situation",
    "mes_dispatch": "diagnosis and procedure are ready, so draft the work order",
}


def _route(request: str, progress: str) -> dict[str, object]:
    if RUNAWAY_MARKER in request.lower():
        # Deliberately faulty supervisor (the "runaway loop" scenario): it never finishes,
        # so the harness's handoff ceiling, not the model, has to stop the run.
        return {"next": "sop_rag", "rationale": "not certain yet, check the SOP again"}
    # Requests naming a machine get the full triage; pure SOP questions only need retrieval.
    wanted = _WORKERS if _machine(request) else ("sop_rag",)
    for worker in wanted:
        if f"- {worker}: not run" in progress:
            return {"next": worker, "rationale": _RATIONALE[worker]}
    return {"next": "finish", "rationale": "everything the operator asked for is answered"}


def _top_finding(findings_json: str, machine: str | None) -> AnomalyFinding | None:
    try:
        report = AnomalyReport.model_validate_json(findings_json)
    except ValidationError:
        return None
    candidates = [f for f in report.findings if machine is None or f.machine_id == machine]
    if not candidates:
        return None
    # Alarms outrank warnings; then the most samples; ties break on signal name (stable).
    return sorted(candidates, key=lambda f: (f.severity != "alarm", -f.sample_count, f.signal))[0]


def _rca(request: str, blocks: Mapping[str, str]) -> dict[str, object]:
    machine = _machine(request)
    finding = _top_finding(blocks.get("anomaly_findings", "{}"), machine)
    if finding is None:
        return {
            "machine_id": machine or "CNC-01",
            "probable_cause": "unknown",
            "confidence": 0.2,
            "evidence": "No threshold breach in the telemetry window for this machine.",
            "recommended_sop_id": None,
        }
    return {
        "machine_id": finding.machine_id,
        "probable_cause": finding.suspected_cause,
        "confidence": 0.9 if finding.severity == "alarm" else 0.6,
        "evidence": (
            f"{finding.signal} peaked at {finding.peak_value:g} vs threshold "
            f"{finding.threshold:g} over {finding.sample_count} samples"
            + (f" ({finding.alarm_code})" if finding.alarm_code else "")
        ),
        "recommended_sop_id": finding.sop_id,
    }


def _sop_answer(request: str, blocks: Mapping[str, str]) -> dict[str, object]:
    """Quote the top-ranked excerpt: grounded by construction, cites only what was retrieved."""
    excerpts = blocks.get("sop_excerpts", "")
    retrieved = list(dict.fromkeys(_EXCERPT_SOP_RE.findall(excerpts)))
    if not retrieved:
        raise ValueError("no SOP excerpts to answer from")
    cited = retrieved[0]
    header, _, rest = excerpts.partition("\n")
    section = header.split("|", 1)[1].strip(" ]") if "|" in header else "the procedure"
    body = " ".join(rest.split("\n\n[", 1)[0].split())
    # Chunks open with their breadcrumb ("SOP-CNC-005 <title> - <section>"): already cited.
    crumb = body.find(section, 0, 400)
    if section != "the procedure" and crumb != -1:
        body = body[crumb + len(section) :].strip() or body
    quote = body if len(body) <= 600 else body[:600].rsplit(" ", 1)[0] + " …"
    return {
        "answer": f"Per {cited} ({section}): {quote}",
        "cited_sop_ids": [cited],
    }


def _draft(request: str, blocks: Mapping[str, str]) -> dict[str, object]:
    rca: RcaFinding | None = None
    if "rca" in blocks:
        try:
            rca = RcaFinding.model_validate_json(blocks["rca"])
        except ValidationError:
            rca = None
    machine = _machine(request) or (rca.machine_id if rca else "CNC-01")
    cause = rca.probable_cause if rca else "unknown"
    if cause == "unknown":
        return {
            "machine_id": machine,
            "title": "Inspect machine after operator report",
            "description": "No confirmed root cause; inspect per the cited SOP.",
            "priority": "medium",
            "work_type": "inspection",
            "sop_id": None,
            "related_alarm_code": None,
        }
    title, description, alarm = _CAUSE_PLAYBOOK[cause]
    return {
        "machine_id": machine,
        "title": title,
        "description": description,
        "priority": "high",
        "work_type": "corrective",
        "sop_id": rca.recommended_sop_id if rca else None,
        "related_alarm_code": alarm,
    }


def demo_reply(messages: Sequence[ChatMessage]) -> str:
    """The deterministic JSON answer for one structured-output request."""
    system, user = messages[0].content, messages[-1].content
    title = _schema_title(system)
    blocks = _blocks(user)
    request = blocks.get("operator_request", "")
    reply: dict[str, object]
    if title == "RouteDecision":
        reply = _route(request, user.rsplit("Progress so far:", 1)[-1])
    elif title == "RcaFinding":
        reply = _rca(request, blocks)
    elif title == "SopAnswer":
        reply = _sop_answer(request, blocks)
    elif title == "WorkOrderDraft":
        reply = _draft(request, blocks)
    else:
        raise ValueError(f"demo model has no answer for schema {title!r}")
    return json.dumps(reply)


def _tokens(text: str) -> int:
    return len(text) // 4 + 1


class DemoLLMClient:
    """``LLMClient`` for demo mode: deterministic, offline, and token-accounted."""

    async def complete(
        self, *, model: str, messages: Sequence[ChatMessage], max_tokens: int
    ) -> LLMResult:
        text = demo_reply(messages)
        return LLMResult(
            text=text,
            model=model,
            prompt_tokens=sum(_tokens(m.content) for m in messages),
            completion_tokens=min(_tokens(text), max_tokens),
        )
