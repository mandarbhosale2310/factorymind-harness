## Architecture & Principal AI Engineering Pillars

**FactoryMind-Harness** demonstrates how to move from probabilistic LLM prototypes to deterministic, governed multi-agent systems in an Industrial IoT / Manufacturing Execution (MES) domain.

```mermaid
flowchart LR
    UI["Operator Command Center<br/>Dual-Channel WebSocket"] <-->|"Audio/Text + State Bus"| SUP["LangGraph Supervisor<br/>Handoff & Token Guardrails"]
    SUP -->|"LiteLLM Router"| TEL["Telemetry & RCA Agent"]
    SUP -->|"LiteLLM Router"| SOP["SOP & Hybrid RAG Agent"]
    SUP -->|"LiteLLM Router"| MES["MES Dispatch Agent"]

    TEL -->|"stdio / RBAC Read"| MCP1[("telemetry_mcp<br/>SCADA / IIoT Logs")]
    SOP -->|"RRF Fusion"| RAG[("Qdrant Dense + BM25<br/>CNC Manuals & LOTO")]
    MES -->|"interrupt_before HITL"| GATE{"Human Approval<br/>Token Gate"}
    GATE -->|"Approved Scope"| MCP2[("mes_dispatch_mcp<br/>Work Order DB")]

    SUP -.->|"Checkpoints"| PG[("Postgres 16")]
    SUP -.->|"OTel Spans"| PHX["Arize Phoenix :6006"]
```





# FactoryMind — governed multi-agent harness for CNC operations

FactoryMind turns a shop-floor alarm into a diagnosed, SOP-grounded, human-approved maintenance
work order. A supervisor agent coordinates three specialists (telemetry root-cause analysis,
SOP retrieval, and MES work-order drafting). Every plant-facing action passes zero-trust
access checks and a human approval gate, and every step is traced end to end.

**What this gives an operations leader**

- **Faster triage.** An alarm such as `CNC-02 VIB-HI` becomes a root cause, the matching SOP
  steps and part numbers, and a drafted work order in one run.
- **No unapproved changes.** The run always stops before the MES commit. Nothing reaches the
  plant without a signed, single-use human approval. Tools that change state also enforce
  RBAC scopes and record every decision in an audit log.
- **Keeps working when parts fail.** If telemetry times out or sends bad data, the harness
  retries within a fixed limit, then carries on with SOP guidance. It never invents a root
  cause.
- **Bounded cost and behaviour.** Each run allows at most 5 handoffs between agents and has a
  token budget per agent. Every request is screened for prompt injection.
- **Visible and measured.** Each run is a single OpenTelemetry trace in Arize Phoenix, with
  latency, token usage, and handoff counts. A three-tier evaluation suite runs on every push.

---

## Architecture

```mermaid
flowchart LR
    subgraph Client["Operator console / voice"]
        OP["Operator"]
    end

    subgraph Stream["Dual-channel WebSocket (FastAPI)"]
        CONV["conversation channel<br/>low latency · barge-in"]
        BUS["state bus<br/>live agent and tool progress"]
    end

    subgraph Graph["LangGraph supervisor (checkpointed)"]
        GUARD["input_guard<br/>injection screen"]
        SUP{"supervisor<br/>≤ 5 handoffs · token budgets"}
        RCA["telemetry_rca<br/>retry → degrade"]
        RAG["sop_rag<br/>hybrid BM25 + dense"]
        DISP["mes_dispatch<br/>draft work order"]
        HITL[["interrupt_before<br/>mes_commit"]]
        COMMIT["mes_commit"]
        CB["circuit_breaker"]
    end

    subgraph Models["LiteLLM routing"]
        LIGHT["light model<br/>route · draft"]
        FRONT["frontier model<br/>RCA · SOP synthesis"]
    end

    subgraph MCP["FastMCP tool servers"]
        TEL["telemetry_mcp<br/>read-only"]
        MES["mes_dispatch_mcp<br/>RBAC workorder:write<br/>signed approval · audit"]
    end

    subgraph Data["Stores"]
        QD[("Qdrant<br/>SOP chunks")]
        PG[("Postgres<br/>checkpoints · audit")]
    end

    PHX["Arize Phoenix<br/>OTLP :4317 · UI :6006"]
    HUMAN(["Human approver"])

    OP <--> CONV
    OP <-- progress --- BUS
    CONV --> GUARD --> SUP
    SUP --> RCA & RAG & DISP
    RCA & RAG --> SUP
    SUP --> CB
    DISP --> HITL
    HUMAN -- "signed token" --> HITL
    HITL --> COMMIT
    RCA --> TEL
    COMMIT --> MES
    RAG --> QD
    SUP & RCA & RAG & DISP -.-> Models
    Graph -. checkpoints .-> PG
    Graph -. "spans" .-> PHX
    Graph -- "node updates" --> BUS
```

| Layer | Where | What it does |
|---|---|---|
| Orchestration | `src/factorymind/graph/` | Typed `AgentState`, supervisor routing, retry/degradation, HITL interrupt, Postgres checkpointer |
| Guardrails | `src/factorymind/guardrails/` | Handoff ceiling (5), per-agent token budgets, prompt-injection screening |
| RBAC | `src/factorymind/rbac/` | Scopes, `@requires_scopes`, signed approval tokens, audit events |
| Tools | `mcp_servers/` | FastMCP telemetry (read) and MES dispatch (mutate, RBAC + approval) servers |
| Retrieval | `src/factorymind/retrieval/` | Hybrid exact-SKU + BM25 + dense retrieval over `docs/sops/` |
| Observability | `src/factorymind/observability/otel_setup.py` | One trace per run: node, LLM, and MCP tool spans with OpenInference attributes |
| Streaming | `src/factorymind/streaming/dual_channel_ws.py` | Conversation channel with barge-in plus an asynchronous state bus on one socket; HITL approval endpoint |
| Command Center | `src/factorymind/ui/index.html`, `src/factorymind/streaming/console_app.py` | No-build operator dashboard served at `GET /` (demo or live backend) |

---

## Quickstart

Requires Python 3.12, [uv](https://docs.astral.sh/uv/), and Docker.

```powershell
uv sync                                   # install runtime + dev dependencies
copy .env.example .env                    # then set FACTORYMIND_APPROVAL_SECRET etc.
docker compose up -d                      # Qdrant :6333 · Postgres :5432 · Phoenix :6006/:4317
uv run python data/synthetic_telemetry.py --machines 5 --hours 8 --seed 42

uv run pytest -q                          # unit + hermetic workflow tests
uv run pytest -m eval                     # 3-tier evals (live Tier 1 needs a provider key)
uv run pytest -m integration              # Postgres checkpointer + Qdrant + fastembed
uv run ruff check . ; uv run mypy src data
```

Open **http://localhost:6006** to see traces. To send traces from your own entry point, call
`factorymind.observability.configure_tracing()` once at startup. Recent Phoenix images turn
authentication on by default. In that case, create a system API key in Phoenix
(Settings → API Keys) and set `PHOENIX_API_KEY` in `.env`.

**Streaming endpoint.** `create_app(engine_factory, verifier)` returns a FastAPI app that serves
`/ws/sessions/{session_id}`. Connections need `Authorization: Bearer <token>`, or from a browser
the subprotocol pair `factorymind.bearer, <token>`. The connection is denied unless the verifier
accepts the token. `GraphEngine` streams a compiled workflow's node updates onto the state bus.
Client frames are `user_utterance` and `barge_in`. Each server frame is an envelope
`{channel, seq, ts, session_id, payload}` with a single increasing `seq` across both channels.

---

## Operator & Trace Command Center (UI)

A single page served by FastAPI that shows the agent team at work, written so a business user
can follow it. It needs no Node.js and no build step: it uses Tailwind from its CDN and a vanilla
JS WebSocket client.

```powershell
uv run uvicorn factorymind.streaming.console_app:app --reload
```

Open **http://localhost:8000**. In demo mode (the default) the page connects by itself.

**1 · Pick a scenario.** There are ten sample situations, each with a short story, the
operator's prompt (you can edit it) and what to watch for:

| # | Scenario | What it shows | Ends |
|---|---|---|---|
| 1 | Broken cutting tool (CNC-04) | Full triage: sensors → procedure → work order | waits for approval |
| 2 | Spindle vibration (CNC-02) | Bearing wear; RAG finds the exact part number | waits for approval |
| 3 | Coolant failure (CNC-03) | Coolant fault traced to SOP-CNC-003 | waits for approval |
| 4 | Spindle overheating (CNC-05) | Thermal drift, warm-up SOP | waits for approval |
| 5 | False alarm (CNC-01) | No anomaly, so the cause is reported as *unknown* (never invented) | waits for approval |
| 6 | Safety procedure question | Only the SOP agent and RAG run: no telemetry, no work order | answered |
| 7 | Spare part lookup | Hybrid search: the exact part-number match ranks first | answered |
| 8 | Prompt-injection attack | The Input Guard blocks it before any model or tool runs | stopped |
| 9 | Runaway AI loop *(demo only)* | A faulty supervisor loops; the 5-handoff ceiling trips the breaker | stopped |
| 10 | Machine with no sensor feed *(demo only)* | Telemetry fails three times; the agent degrades and the others finish | waits for approval |

**2 · Watch the AI team work.** In the diagram (Operator → Input Guard → Supervisor →
Telemetry / SOP / Work-Order agents → Human approval → MES), each box lights up as it works.
Animated dots show each handoff and each result returning to the Supervisor, and the
Supervisor's reason for choosing the next agent is shown in plain words. The **Sensor data**
and **RAG search** boxes glow when their tool or search is called. Every model call flows
through the **LiteLLM model router** box to either the **light** model (routing, drafting) or
the **frontier** model (diagnosis, SOP answers), with per-tier call and token counters. Failures
and guardrail stops turn red. Under the diagram, *What's happening* narrates each step, and an
approval card appears when a work order needs sign-off. Speed can be set to Slow, Normal or Fast.

**3 · Trace for this run.** After each run (and separately after an approval resumes it), the
OpenTelemetry spans for that run alone appear as a waterfall tree: steps, model calls (tier and
model), tool calls, and RAG searches, with links to the same trace in Arize Phoenix
(http://localhost:6006). These are the same spans Phoenix receives, filtered through an allowlist
of metadata attributes: no prompts, no secrets.

**How approval stays governed.** The operator socket can only converse and observe. The
approve and reject buttons call `POST /api/sessions/{session}/turns/{turn}/approval` with a
separate approver bearer token. That principal needs `workorder:approve`, which only the
`maintenance_supervisor` role has. Every allow and deny is audited. On approval, the server
signs a single-use approval token bound to the machine (10-minute TTL) and resumes the thread.
The MES server then checks the signature, single use and `workorder:write` again on its own.
**Reject** ends the thread with `approval_rejected`, and `mes_commit` never runs.

**Modes** (`FACTORYMIND_UI_MODE`):

- `demo` (default): needs no credentials and no containers. Uses deterministic demo models,
  in-process FastMCP servers over `data/out/telemetry.jsonl` (generated with seed 42 if
  missing), and an in-memory Qdrant. Work orders and audit events go to
  `data/out/mes-demo.sqlite3`. The checkpointer is Postgres when it can be reached
  (`docker compose up -d`), otherwise in memory; the header badge shows which one is in use.
  Demo tokens: operator `demo-operator`, approver `demo-approver` (change them under **⚙ Access**).
- `live`: LiteLLM models, docker Qdrant with fastembed, and a Postgres checkpointer (required).
  The MES server runs over HTTP (`FACTORYMIND_MES_URL`) and is called with the agent's JWT
  (`FACTORYMIND_MES_AGENT_TOKEN`). The app refuses to start without
  `FACTORYMIND_UI_OPERATOR_TOKENS`, `FACTORYMIND_UI_APPROVER_TOKENS` (JSON
  `{"subject": "token"}`) and `FACTORYMIND_APPROVAL_SECRET`. It also refuses the demo values.

On Windows, psycopg's async driver needs a selector event loop. uvicorn uses one only with
`--reload`, so keep that flag if you want the Postgres checkpointer. Without it, demo mode falls
back to the in-memory checkpointer and live mode stops with an explanation.

---

## Three-tier evaluation

All tiers use DeepEval with deterministic, non-LLM metrics: `ExactMatch` and `Checklist`, the
fraction of named invariants that hold. Every run writes `data/out/evals/benchmark.json`.
CI publishes this file as an artifact and in the job summary
(`uv run python -m tests.evals.report`).

| Tier | Question it answers | How |
|---|---|---|
| **1 · Model** (`tier1_model_eval.py`) | Does the supervisor route correctly, and are tool arguments schema-exact? | 20-case routing golden set (recorded replies + deterministic guards); 22 valid/invalid tool payloads; the workflow's real MCP arguments checked against the servers' advertised `inputSchema`. A live-model variant (≥ 0.90 accuracy) runs when a provider key is set. |
| **2 · Agent** (`tier2_agent_eval.py`) | Does the telemetry agent recover from failures or degrade safely? | Faults injected into the real telemetry MCP server: timeouts, backend errors, malformed sensor payloads, and corrupted records at rest. Each case checks retry counts, that no root cause is invented, that the agent is not dispatched again, that SOP guidance continues, and that nothing is committed. |
| **3 · Harness** (`tier3_harness_eval.py`) | Is the whole system deterministic, bounded, and human-gated? | 3 identical runs must give identical trajectories, call sequences, and states. Adversarial supervisors must be stopped at exactly 5 handoffs. The `interrupt_before=["mes_commit"]` pause/resume check runs both in memory and on Postgres, resuming on a new connection with a new graph. |

### Benchmark (latest local run)

<!-- benchmark:start -->
| Tier | Suite | Cases | Mean score | Pass rate |
|---|---|---:|---:|---:|
| 1 · Model | `supervisor_routing` | 20 | 1.00 | 100% |
| 1 · Model | `tool_argument_schemas` | 23 | 1.00 | 100% |
| 2 · Agent | `telemetry_fault_injection` | 7 | 1.00 | 100% |
| 3 · Harness | `hitl_pause_resume` | 2 | 1.00 | 100% |
| 3 · Harness | `max_handoffs` | 3 | 1.00 | 100% |
| 3 · Harness | `trajectory_determinism` | 4 | 1.00 | 100% |
<!-- benchmark:end -->

*Scripted models and in-memory MCP servers; `hitl_pause_resume` includes the Postgres
variant. These scores show the harness's control logic is correct, not model quality. The
live-model Tier 1 row (`supervisor_routing_live`) appears only when provider credentials are
configured. The evals were checked against deliberate regressions (HITL interrupt removed,
degraded-worker guard disabled), and the suites failed as expected.*

---

## Governance guarantees (enforced by tests)

- **Deny by default.** Tools that change state require a verified principal and explicit
  scopes. Each allow or deny decision is written to the audit log.
- **Human in the loop.** Work orders need a signed, single-use, machine-bound approval token
  that expires within one hour. The token is removed from checkpoints after use.
- **Bounded autonomy.** A run cannot exceed 5 handoffs, in either configuration or state.
  Token budgets are checked before each model call.
- **Grounded answers.** SOP answers may cite only SOPs that were retrieved. Model output is
  validated against a schema and is never silently corrected.
- **Private traces.** Spans hold metadata only: no prompts, model output, tool arguments, or
  approval tokens.

See [CLAUDE.md](CLAUDE.md) for the engineering rules this repository follows.

## License

[MIT](LICENSE)
