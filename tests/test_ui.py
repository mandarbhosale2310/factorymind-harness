"""Command Center UI: GET / renders the dashboard; every sample scenario streams the story the
page animates (hand-offs, light/frontier model calls, tools, RAG, guardrails) and its own trace;
the HITL card's approve/reject path resumes (or closes) the checkpointed thread.

Runs the real demo composition (``build_console_app``): deterministic demo models, in-process
FastMCP servers, in-memory Qdrant and checkpointer. Hermetic: no network, no containers.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketTestSession

from factorymind.config import HarnessSettings
from factorymind.streaming.console_app import (
    DEMO_APPROVER_TOKEN,
    DEMO_OPERATOR_TOKEN,
    ConsoleSettings,
    build_console_app,
)
from factorymind.streaming.dual_channel_ws import BEARER_SUBPROTOCOL, Envelope
from factorymind.streaming.scenarios import SCENARIOS, Scenario

SCENARIO = (
    "CNC-04 tripped TOOL-BRK: spindle load spiked above 110% and the cycle went to feed hold. "
    "Check the telemetry, find the SOP, and raise a work order."
)
PANELS = ("panel-scenarios", "panel-workflow", "panel-trace", "approval-card", "answer-card")
Frame = dict[str, Any]


@pytest.fixture
def mes_db(tmp_path: Path) -> Path:
    return tmp_path / "mes-demo.sqlite3"


@pytest.fixture
def client(mes_db: Path, telemetry_path: Path) -> Iterator[TestClient]:
    settings = ConsoleSettings(
        _env_file=None,
        ui_checkpointer="memory",
        telemetry_path=telemetry_path,
        demo_mes_db_path=mes_db,
    )
    app = build_console_app(settings, HarnessSettings(_env_file=None), tracing=False)
    with TestClient(app) as c:
        yield c


def work_orders(db: Path) -> list[tuple[str, str, str]]:
    with closing(sqlite3.connect(db)) as conn:
        rows = conn.execute("SELECT machine_id, approved_by, related_alarm_code FROM work_orders")
        return [tuple(r) for r in rows]


def audit_decisions(db: Path, tool: str) -> list[str]:
    with closing(sqlite3.connect(db)) as conn:
        rows = conn.execute("SELECT decision FROM audit_log WHERE tool = ?", (tool,))
        return [r[0] for r in rows]


SPEECH_END = {"turn_complete", "turn_cancelled"}


def receive_until(
    ws: WebSocketTestSession, done: str, frames: list[Frame], *, speech: bool = False
) -> list[Frame]:
    """Collect frames until a ``run_finished`` with status ``done`` (and, with ``speech``,
    until the conversation channel has ended too). Validates every frame as an Envelope."""
    run_done = speech_done = False
    while not (run_done and (speech_done or not speech)):
        frame: Frame = ws.receive_json()
        Envelope.model_validate(frame)  # every frame is a well-formed typed envelope
        frames.append(frame)
        payload = frame["payload"]
        run_done |= payload["type"] == "run_finished" and payload["status"] == done
        speech_done |= payload["type"] in SPEECH_END
    return frames


def payloads(frames: list[Frame], kind: str) -> list[Frame]:
    return [f["payload"] for f in frames if f["payload"]["type"] == kind]


def connect(client: TestClient, session: str) -> Any:
    return client.websocket_connect(
        f"/ws/sessions/{session}", subprotocols=[BEARER_SUBPROTOCOL, DEMO_OPERATOR_TOKEN]
    )


def run_scenario(ws: WebSocketTestSession, frames: list[Frame]) -> Frame:
    ws.send_json({"type": "user_utterance", "turn_id": "t1", "text": SCENARIO})
    receive_until(ws, "paused_for_approval", frames, speech=True)
    (required,) = payloads(frames, "approval_required")
    return required


# ------------------------------------------------------------------------------ dashboard


def test_get_root_renders_the_command_center(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert page.headers["cache-control"] == "no-store"
    csp = page.headers["content-security-policy"]
    assert "https://cdn.tailwindcss.com" in csp
    assert "frame-ancestors 'none'" in csp
    html = page.text
    for panel in PANELS:
        assert f'id="{panel}"' in html
    assert '<script src="https://cdn.tailwindcss.com"></script>' in html
    assert 'id="phoenix-link"' in html
    assert "factorymind.bearer" in html  # browser WebSocket auth
    for button in ("btn-run", "btn-approve", "btn-reject"):
        assert f'id="{button}"' in html
    for box in ("Supervisor", "Telemetry Agent", "SOP Agent", "Work-Order Agent", "RAG search"):
        assert f'title: "{box}"' in html  # workflow diagram boxes
    for box in ("Light model", "Frontier model", "Human approval", "Breaker"):
        assert f'title: "{box}"' in html
    assert "innerHTML" not in html  # server data is only ever rendered as text


def test_console_config_is_typed_and_secret_free(client: TestClient) -> None:
    config = client.get("/api/console/config").json()
    assert config["phoenix_url"] == "http://localhost:6006"
    assert config["max_handoffs"] == 5
    assert set(config["token_budgets"]) == {
        "supervisor",
        "telemetry_rca",
        "sop_rag",
        "mes_dispatch",
    }
    assert "secret" not in client.get("/api/console/config").text.lower()


def test_socket_refuses_a_bad_operator_token(client: TestClient) -> None:
    from starlette.websockets import WebSocketDisconnect

    with (
        pytest.raises(WebSocketDisconnect) as info,
        client.websocket_connect("/ws/sessions/s1", subprotocols=[BEARER_SUBPROTOCOL, "nope"]),
    ):
        pass
    assert info.value.code == 1008


# ---------------------------------------------------------------------- live event stream


def test_cnc04_scenario_streams_nodes_tools_rag_and_the_interrupt(
    client: TestClient, mes_db: Path
) -> None:
    frames: list[Frame] = []
    with connect(client, "ui-stream") as ws:
        assert ws.accepted_subprotocol == BEARER_SUBPROTOCOL
        required = run_scenario(ws, frames)

    assert [f["seq"] for f in frames] == list(range(1, len(frames) + 1))
    assert all(f["session_id"] == "ui-stream" for f in frames)
    nodes = [p["node"] for p in payloads(frames, "node_progress")]
    assert nodes == [
        "input_guard",
        "supervisor",
        "telemetry_rca",
        "supervisor",
        "sop_rag",
        "supervisor",
        "mes_dispatch",
    ]
    last = payloads(frames, "node_progress")[-1]
    assert (last["handoff_count"], last["max_handoffs"]) == (3, 5)
    assert all(last["token_usage"][a] > 0 for a in ("supervisor", "telemetry_rca", "sop_rag"))

    (tool,) = payloads(frames, "tool_result")
    assert (tool["server"], tool["tool"], tool["machine_id"]) == (
        "telemetry_mcp",
        "detect_anomalies",
        "CNC-04",
    )
    assert any(f["alarm_code"] == "TOOL-BRK" for f in tool["payload"]["findings"])

    (rag,) = payloads(frames, "retrieval_result")
    assert 1 <= len(rag["hits"]) <= 5
    assert rag["hits"][0]["sop_id"] == "SOP-CNC-002"  # exact TOOL-BRK identifier ranks first
    scores = [h["rrf_score"] for h in rag["hits"]]
    assert scores == sorted(scores, reverse=True)
    assert all("text" not in h for h in rag["hits"])  # scores only, never chunk text

    draft = required["draft"]
    assert (draft["machine_id"], draft["sop_id"], draft["related_alarm_code"]) == (
        "CNC-04",
        "SOP-CNC-002",
        "TOOL-BRK",
    )
    convo = [f["payload"]["type"] for f in frames if f["channel"] == "conversation"]
    assert "turn_complete" in convo
    assert work_orders(mes_db) == []  # nothing reaches the MES without a human


def test_barge_in_cancels_speech_while_agents_keep_streaming(client: TestClient) -> None:
    frames: list[Frame] = []
    with connect(client, "ui-barge") as ws:
        ws.send_json({"type": "user_utterance", "turn_id": "t1", "text": SCENARIO})
        ws.send_json({"type": "barge_in", "turn_id": "t1"})
        receive_until(ws, "paused_for_approval", frames, speech=True)
    convo = [f["payload"] for f in frames if f["channel"] == "conversation"]
    assert {"type": "turn_cancelled", "turn_id": "t1", "reason": "barge_in"} in convo
    assert not any(p["type"] == "turn_complete" for p in convo)
    assert payloads(frames, "approval_required")


# --------------------------------------------------------------------------- HITL approval


def test_approve_resumes_the_thread_and_dispatches_the_work_order(
    client: TestClient, mes_db: Path
) -> None:
    frames: list[Frame] = []
    with connect(client, "ui-approve") as ws:
        run_scenario(ws, frames)
        auth = {"Authorization": f"Bearer {DEMO_APPROVER_TOKEN}"}
        url = "/api/sessions/ui-approve/turns/t1/approval"
        response = client.post(url, json={"decision": "approve"}, headers=auth)
        receive_until(ws, "completed", frames)
        again = client.post(url, json={"decision": "approve"}, headers=auth)

    assert response.status_code == 200
    outcome = response.json()
    assert outcome["decision"] == "approved"
    assert outcome["approver"] == "demo-supervisor"
    assert outcome["status"] == "completed"
    assert re.fullmatch(r"WO-\d{6}", outcome["work_order_id"])
    assert again.status_code == 409  # the thread is no longer paused

    (resolved,) = payloads(frames, "approval_resolved")
    assert resolved == {
        "type": "approval_resolved",
        "turn_id": "t1",
        "decision": "approved",
        "approver": "demo-supervisor",
    }
    assert payloads(frames, "node_progress")[-1]["node"] == "mes_commit"
    receipt = payloads(frames, "tool_result")[-1]
    assert (receipt["server"], receipt["tool"]) == (
        "mes_dispatch_mcp",
        "create_maintenance_work_order",
    )
    assert receipt["payload"]["work_order_id"] == outcome["work_order_id"]
    assert receipt["payload"]["approved_by"] == "demo-supervisor"
    assert "approval_token" not in str(frames)
    assert [f["seq"] for f in frames] == list(range(1, len(frames) + 1))

    assert work_orders(mes_db) == [("CNC-04", "demo-supervisor", "TOOL-BRK")]
    assert audit_decisions(mes_db, "approve_work_order") == ["allow", "allow"]
    assert audit_decisions(mes_db, "create_maintenance_work_order").count("allow") == 2


def test_reject_closes_the_thread_without_a_work_order(client: TestClient, mes_db: Path) -> None:
    frames: list[Frame] = []
    with connect(client, "ui-reject") as ws:
        run_scenario(ws, frames)
        response = client.post(
            "/api/sessions/ui-reject/turns/t1/approval",
            json={"decision": "reject"},
            headers={"Authorization": f"Bearer {DEMO_APPROVER_TOKEN}"},
        )
        receive_until(ws, "terminated", frames)

    assert response.status_code == 200
    assert response.json()["status"] == "terminated"
    assert response.json()["reason"] == "approval_rejected"
    assert response.json()["work_order_id"] is None
    assert payloads(frames, "approval_resolved")[0]["decision"] == "rejected"
    assert payloads(frames, "run_finished")[-1]["reason"] == "approval_rejected"
    reply = payloads(frames, "final_response")[-1]
    assert reply["headline"].startswith("Understood: the work order was rejected")
    assert reply["sections"][-1]["label"] == "Rejected work order"
    assert work_orders(mes_db) == []
    assert audit_decisions(mes_db, "create_maintenance_work_order") == []


def test_operator_token_cannot_approve_and_the_denial_is_audited(
    client: TestClient, mes_db: Path
) -> None:
    frames: list[Frame] = []
    with connect(client, "ui-deny") as ws:
        run_scenario(ws, frames)
        response = client.post(
            "/api/sessions/ui-deny/turns/t1/approval",
            json={"decision": "approve"},
            headers={"Authorization": f"Bearer {DEMO_OPERATOR_TOKEN}"},
        )
    assert response.status_code == 401
    assert work_orders(mes_db) == []
    assert audit_decisions(mes_db, "approve_work_order") == ["deny"]


# ------------------------------------------------------------------------ sample scenarios


def test_config_lists_the_ten_scenarios_and_model_tiers(client: TestClient) -> None:
    config = client.get("/api/console/config").json()
    ids = [s["id"] for s in config["scenarios"]]
    assert ids == [s.id for s in SCENARIOS]
    assert len(ids) == 10
    assert config["light_model"].startswith("demo-light")
    assert config["frontier_model"].startswith("demo-frontier")


def run_prompt(client: TestClient, session: str, scenario: Scenario) -> list[Frame]:
    frames: list[Frame] = []
    with connect(client, session) as ws:
        ws.send_json({"type": "user_utterance", "turn_id": "t1", "text": scenario.prompt})
        receive_until(ws, scenario.outcome, frames)
    return frames


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.id)
def test_every_scenario_reaches_its_promised_outcome(
    client: TestClient, mes_db: Path, scenario: Scenario
) -> None:
    frames = run_prompt(client, f"sc-{scenario.id}", scenario)
    finished = payloads(frames, "run_finished")[-1]
    assert (finished["status"], finished["reason"]) == (scenario.outcome, scenario.outcome_reason)
    # the operator always gets a reply, just before the run ends
    (reply,) = payloads(frames, "final_response")
    kinds = [f["payload"]["type"] for f in frames if f["channel"] == "state"]
    assert kinds.index("final_response") == len(kinds) - 2
    assert reply["status"] == scenario.outcome
    assert reply["headline"]

    llm = payloads(frames, "llm_call")
    (trace,) = payloads(frames, "trace_ready")
    spans = trace["spans"]
    # the trace is this run's only: one trace id, rooted at this turn's thread
    assert {s["trace_id"] for s in spans} == {trace["trace_id"]}
    (root,) = [s for s in spans if s["parent_id"] is None]
    assert root["attributes"]["harness.thread_id"] == f"sc-{scenario.id}-t1"
    # every live model call on the bus is a span in the trace, and vice versa
    assert len(llm) == len([s for s in spans if s["kind"] == "LLM"])
    for span in spans:  # metadata only
        assert not {"llm.prompt", "input.value", "output.value"} & set(span["attributes"])

    if scenario.id == "prompt-injection":
        assert llm == []  # blocked before any model
        assert payloads(frames, "agent_output")[0]["headline"].startswith("Request blocked")
        return
    route = [c for c in llm if c["task"] == "route"]
    assert route
    assert all(c["tier"] == "light" for c in route)  # routing goes to the light model
    decisions = [p for p in payloads(frames, "node_progress") if p["node"] == "supervisor"]
    assert all(d["next_step"] and d["route_rationale"] for d in decisions)
    assert payloads(frames, "rag_search")  # every non-blocked scenario consults the SOPs

    if scenario.outcome == "paused_for_approval":
        assert payloads(frames, "approval_required")[0]["draft"]
        assert work_orders(mes_db) == []
    if scenario.outcome == "paused_for_approval":
        assert reply["sections"][-1]["label"] == "Proposed work order"
    if scenario.id in ("sop-question", "part-lookup"):
        assert [s["label"] for s in reply["sections"]] == ["Procedure"]  # the cited answer
        assert reply["sections"][0]["source"].startswith("SOP-CNC-")
        assert {c["agent"] for c in llm} == {"supervisor", "sop_rag"}  # no telemetry, no order
        assert decisions[-1]["next_step"] == "finish"
    if scenario.id == "part-lookup":
        assert payloads(frames, "retrieval_result")[0]["hits"][0]["sop_id"] == "SOP-CNC-004"
    if scenario.id == "tool-breakage":
        tiers = {(c["agent"], c["tier"]) for c in llm}
        assert ("telemetry_rca", "frontier") in tiers
        assert ("sop_rag", "frontier") in tiers
        assert ("mes_dispatch", "light") in tiers
    if scenario.id == "healthy-machine":
        assert any(
            o["headline"].startswith("No fault found") for o in payloads(frames, "agent_output")
        )
    if scenario.id == "sensor-outage":
        attempts = [t["outcome"] for t in payloads(frames, "tool_call")]
        assert attempts == ["ToolError"] * 3  # bounded retries, then degrade
        progress = payloads(frames, "node_progress")
        assert "telemetry_rca" in progress[-1]["degraded"]
        assert not any(c["agent"] == "telemetry_rca" for c in llm)  # no diagnosis invented
    if scenario.id == "runaway-loop":
        assert payloads(frames, "node_progress")[-1]["node"] == "circuit_breaker"
        assert max(p["handoff_count"] for p in payloads(frames, "node_progress")) == 5


def test_resume_after_approval_streams_its_own_trace(client: TestClient) -> None:
    frames: list[Frame] = []
    with connect(client, "ui-resume-trace") as ws:
        run_scenario(ws, frames)
        client.post(
            "/api/sessions/ui-resume-trace/turns/t1/approval",
            json={"decision": "approve"},
            headers={"Authorization": f"Bearer {DEMO_APPROVER_TOKEN}"},
        )
        receive_until(ws, "completed", frames)
    run, resume = payloads(frames, "trace_ready")
    assert (run["run"], resume["run"]) == ("run", "resume")
    assert run["trace_id"] != resume["trace_id"]
    names = {s["name"] for s in resume["spans"]}
    assert "mcp.client.create_maintenance_work_order" in names
    calls = payloads(frames, "tool_call")
    assert calls[-1]["tool"] == "create_maintenance_work_order"
    assert calls[-1]["outcome"] == "ok"
    paused, done = payloads(frames, "final_response")
    assert paused["status"] == "paused_for_approval"
    assert done["status"] == "completed"
    assert done["headline"].startswith("Done: work order WO-")
    assert done["sections"][-1]["label"] == "Work order"
