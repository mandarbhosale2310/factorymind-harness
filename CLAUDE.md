# CLAUDE.md — factorymind-harness

Enterprise Manufacturing Multi-Agent Harness. A set of cooperating agents for CNC / shop-floor
operations: telemetry anomaly triage, SOP-grounded troubleshooting (RAG), and controlled
maintenance actions (work orders, setpoint changes, lockouts).

This file is binding. When a rule here conflicts with a convenience shortcut, the rule wins.

---

## Stack (fixed — do not substitute)

| Concern            | Choice                                                     |
|--------------------|------------------------------------------------------------|
| Language           | Python **3.12** (`requires-python = ">=3.12,<3.13"`)       |
| Packaging / envs   | **uv** only — `uv add`, `uv sync`, `uv run`. Never `pip install`, never a hand-made venv. |
| Orchestration      | **LangGraph** (typed state graphs, checkpointing, `interrupt` for human approval) |
| Tool servers       | **FastMCP** (every agent-callable tool is an MCP tool)     |
| Vector store       | **Qdrant** (SOP / manual chunks)                           |
| Relational store   | **Postgres** (LangGraph checkpointer, RBAC audit log, Phoenix storage) |
| Observability      | **OpenTelemetry** → **Arize Phoenix** (OTLP gRPC `localhost:4317`, UI `http://localhost:6006`) |
| Testing / evals    | **pytest** (unit + integration) and **DeepEval** (LLM / agent evals) |
| Lint / types       | ruff, mypy `--strict` with the pydantic plugin             |

Adding a new runtime dependency requires a one-line justification in the PR / commit message.

## Layout

```
src/factorymind/
  schemas/        # Pydantic agent I/O models (RouteDecision, RcaFinding, SopAnswer, ...)
  rbac/           # Principals, scopes, @requires_scopes, approval tokens, audit log
  guardrails/     # Handoff ceiling, token budgets, input sanitization (policy.py)
  graph/          # LangGraph state, model router, agent nodes, checkpointer, HITL interrupt
  retrieval/      # Qdrant ingestion + hybrid (exact/BM25/dense) retrieval
  observability/  # OTel + Phoenix setup (otel_setup.py: run/node/llm/tool spans)
  streaming/      # FastAPI dual-channel WebSocket (conversation + state bus, barge-in),
                  #   HITL approval endpoint, console_app.py (Command Center composition root),
                  #   demo_models.py (deterministic offline models for demo mode)
  ui/             # index.html: no-build Command Center (Tailwind CDN + vanilla JS), served at GET /
  config.py       # HarnessSettings (FACTORYMIND_* env vars)
mcp_servers/      # FastMCP servers: telemetry_mcp (read), mes_dispatch_mcp (mutate, RBAC)
tests/
  unit/           # fast, hermetic, no network/containers — run after every module
  evals/          # DeepEval suites tier{1,2,3}_*_eval.py + golden/ (marker: eval)
  test_*.py       # workflow + MCP tests; container-backed cases marked `integration`
  harness.py, backends.py, fakes.py, faults.py   # shared scripted harness and test doubles
data/             # synthetic data generators; output goes to data/out/ (git-ignored)
docs/sops/        # CNC SOP markdown with YAML front-matter (RAG corpus)
infra/            # container init scripts
```

## Commands

```powershell
uv sync                                   # install deps (incl. dev group)
docker compose up -d                      # Qdrant :6333, Postgres :5432, Phoenix :6006/:4317
uv run python data/synthetic_telemetry.py --machines 5 --hours 8 --seed 42
uv run pytest tests/unit -q               # mandatory after every module
uv run pytest -m integration              # requires containers
uv run pytest -m eval                     # DeepEval suites (live Tier 1 needs LLM credentials)
uv run uvicorn factorymind.streaming.console_app:app --reload   # Command Center UI on :8000
uv run ruff check . ; uv run ruff format --check .
uv run mypy src data
```

---

## Rule 1 — Typed Pydantic schemas everywhere

- Pydantic **v2** only. Default model config:
  `model_config = ConfigDict(extra="forbid", frozen=True)`. Relax `frozen` only with a comment
  explaining why.
- Every boundary is a model: LangGraph state, agent inputs/outputs, MCP tool inputs/outputs,
  telemetry records, SOP chunks, RBAC principals, audit events.
- No bare `dict`, `Any`, or untyped JSON crossing a module boundary. Use `Literal`/`Enum` for
  closed sets (alarm codes, anomaly labels, scopes).
- Physical quantities carry their unit in the field name (`spindle_temp_c`, `coolant_flow_lpm`,
  `vibration_mm_s`) and have `Field(ge=..., le=...)` physical bounds.
- Timestamps are timezone-aware UTC (`AwareDatetime`).
- LLM structured output is parsed into a model and validated; a validation failure is an error
  path, never silently coerced.

## Rule 2 — Zero-trust RBAC on state-mutating tools

Every tool is classified as **read** or **mutate**. Mutating = anything that changes the plant,
a work-order system, a setpoint, a lockout state, or the SOP corpus.

- Every mutating tool **must** be decorated with `@requires_scopes(...)` from
  `factorymind.rbac`, declaring the minimal scopes, e.g.:
  - `workorder:write` — create/update maintenance work orders
  - `machine:setpoint:write` — change feeds/speeds/coolant setpoints *(safety-critical)*
  - `machine:lockout` — request LOTO / machine lockout *(safety-critical)*
  - `sop:write` — modify the SOP corpus
- **Deny by default.** Missing principal, unverifiable principal, or missing scope → raise
  `PermissionDenied`. No fallbacks, no "admin" bypass, no wildcard scopes (`*`) for agents.
- **Verify on every call.** The principal comes from the verified request context (signed token
  / MCP auth), never from tool arguments or LLM output, and is never cached across calls.
- **Audit every decision** (allow and deny) to the Postgres audit log as a typed `AuditEvent`
  (principal, tool, scopes required/held, args hash, decision, trace id).
- **Human-in-the-loop for safety-critical scopes:** tools requiring `machine:setpoint:write` or
  `machine:lockout` must pass through a LangGraph `interrupt` for explicit human approval
  before execution, in addition to the scope check.
- Agents get least-privilege scope sets defined in one place (`ROLE_SCOPES` in
  `rbac/core.py`); the triage and SOP agents are read-only.
- **Every mutating tool has a unit test proving it is denied** without the scope (and without a
  principal), and that the denial is audited.

## Rule 3 — Mandatory pytest verification after every module

After creating or modifying **any** module:

1. Write/update its tests in `tests/unit/test_<module>.py` (hermetic: no network, no
   containers, no real LLM — fake/stub them).
2. Run `uv run pytest tests/unit -q`, `uv run ruff check .`, and `uv run mypy src data`.
3. Do not start the next module until all three pass. Report the actual command output — never
   claim tests pass without running them.

Additional expectations:
- Agent/LLM behaviour (faithfulness to SOPs, tool-selection correctness, refusal of unsafe
  actions) is covered by DeepEval suites in `tests/evals/`, marked `@pytest.mark.eval`.
- Container-backed tests are marked `@pytest.mark.integration`; most run as the `integration`
  parameter of a test that also has a hermetic variant (see `tests/backends.py`).
- Both markers are excluded from the default run (see `pyproject.toml`).

---

## Conventions

- **Tracing:** every LangGraph node and every MCP tool call emits an OTel span (via
  `factorymind.observability`); include `machine_id`, tool name, and RBAC decision as attributes.
  Never put secrets or raw prompts containing credentials in span attributes.
- **Config/secrets:** via `pydantic-settings` reading `.env`. `.env.example` documents every
  variable; `.env` is never committed.
- **Determinism:** data generators and tests take an explicit seed.
- **SOP thresholds are ground truth.** Alarm thresholds in `data/synthetic_telemetry.py`
  (constants at top of file) must match `docs/sops/*.md`. Change both together.
- Small, typed, pure functions where possible; side effects (DB, Qdrant, MCP I/O) at the edges.
- Do not commit unless asked.
