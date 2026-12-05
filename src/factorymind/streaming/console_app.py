"""Composition root for the Operator & Trace Command Center (``GET /`` + ``/ws`` + approvals).

Run it with::

    uv run uvicorn factorymind.streaming.console_app:app --reload

Two backends, chosen by ``FACTORYMIND_UI_MODE``:

- ``demo`` (default): deterministic ``DemoLLMClient`` models, in-process FastMCP telemetry and
  MES servers over ``data/out`` (synthetic telemetry generated with seed 42 if missing), an
  in-memory Qdrant with a hashing embedder, and the Postgres checkpointer when it can be
  reached (otherwise in memory). Needs no credentials and no containers. Ships well-known demo
  bearer tokens, which the page prefills.
- ``live``: LiteLLM models, docker Qdrant + fastembed, Postgres checkpointer (required), the
  MES server over HTTP with the agent's JWT. Refuses to start without explicit operator and
  approver tokens and an approval secret.

Importing this module only reads settings; every connection is opened in the app lifespan.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import sys
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from fastapi import FastAPI
from fastmcp import Client
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from qdrant_client import QdrantClient

from data.synthetic_telemetry import generate_readings, write_jsonl
from factorymind.config import HarnessSettings
from factorymind.graph.router import LiteLLMClient, LLMClient, ModelRouter
from factorymind.graph.state import checkpoint_serializer
from factorymind.graph.workflow import (
    FastMCPToolCaller,
    Graph,
    WorkflowDeps,
    build_workflow,
    postgres_checkpointer,
)
from factorymind.observability import TracingSettings, configure_tracing, shutdown_tracing
from factorymind.observability.live import LiveSpanTap, live_span_tap
from factorymind.rbac import ROLE_SCOPES, AuditEvent, AuditSink, Principal
from factorymind.retrieval.hybrid_rag import (
    Embedder,
    FastEmbedEmbedder,
    HashingEmbedder,
    HybridRetriever,
    load_sop_chunks,
)
from factorymind.streaming.demo_models import DemoLLMClient
from factorymind.streaming.dual_channel_ws import (
    ApprovalGate,
    ApproverVerifier,
    ConsoleConfig,
    ConversationEngine,
    GraphEngine,
    TokenVerifier,
    create_app,
)
from factorymind.streaming.scenarios import SCENARIOS
from mcp_servers.mes_dispatch_mcp import MesDatabase, SqliteAuditSink, build_mes_server
from mcp_servers.settings import McpSettings
from mcp_servers.telemetry_mcp import TelemetryStore, build_telemetry_server

_log = logging.getLogger("factorymind.console")
_DATA_OUT: Final = Path(__file__).resolve().parents[3] / "data" / "out"

#: Demo-only credentials. Published to the page in demo mode; rejected in live mode.
DEMO_OPERATOR_TOKEN: Final = "demo-operator"  # noqa: S105 - public demo credential
DEMO_APPROVER_TOKEN: Final = "demo-approver"  # noqa: S105 - public demo credential
DEMO_APPROVAL_SECRET: Final = SecretStr("factorymind-demo-approval-secret-not-for-production")
#: The in-process MES server's caller in demo mode: the maintenance agent's least privilege.
DEMO_AGENT: Final = Principal(subject="agent-maintenance", scopes=ROLE_SCOPES["maintenance_agent"])
POSTGRES_CONNECT_TIMEOUT_S: Final = 3.0
DEMO_LIGHT_MODEL: Final = "demo-light"
DEMO_FRONTIER_MODEL: Final = "demo-frontier"

CheckpointerKind = Literal["postgres", "memory"]


class ConsoleSettings(BaseSettings):
    """``FACTORYMIND_UI_*`` and related variables (see ``.env.example``)."""

    # extra="ignore" (not "forbid"): the shared .env also holds other services' variables.
    model_config = SettingsConfigDict(
        env_prefix="FACTORYMIND_", env_file=".env", extra="ignore", frozen=True
    )

    ui_mode: Literal["demo", "live"] = "demo"
    #: ``auto``: Postgres if reachable (demo falls back to memory); live always needs Postgres.
    ui_checkpointer: Literal["auto", "postgres", "memory"] = "auto"
    #: JSON objects mapping subject -> bearer token, e.g. ``{"operator-ana": "<random>"}``.
    ui_operator_tokens: dict[str, SecretStr] = Field(default_factory=dict)
    ui_approver_tokens: dict[str, SecretStr] = Field(default_factory=dict)
    approval_secret: SecretStr | None = None
    phoenix_ui_url: str = "http://localhost:6006"
    telemetry_path: Path = _DATA_OUT / "telemetry.jsonl"
    demo_mes_db_path: Path = _DATA_OUT / "mes-demo.sqlite3"
    # live mode: the MES MCP server over HTTP, called with the maintenance agent's JWT
    mes_url: str | None = None
    mes_agent_token: SecretStr | None = None


@dataclass(frozen=True, slots=True)
class ConsoleCredentials:
    operators: Mapping[str, SecretStr]
    approvers: Mapping[str, SecretStr]
    approval_secret: SecretStr
    demo_defaults: bool


def resolve_credentials(settings: ConsoleSettings) -> ConsoleCredentials:
    """Credentials for the mode. Live mode fails closed on anything missing or demo-valued."""
    if settings.ui_mode == "demo":
        defaults = not settings.ui_operator_tokens and not settings.ui_approver_tokens
        return ConsoleCredentials(
            operators=settings.ui_operator_tokens
            or {"demo-operator": SecretStr(DEMO_OPERATOR_TOKEN)},
            approvers=settings.ui_approver_tokens
            or {"demo-supervisor": SecretStr(DEMO_APPROVER_TOKEN)},
            approval_secret=settings.approval_secret or DEMO_APPROVAL_SECRET,
            demo_defaults=defaults,
        )
    missing = [
        name
        for name, value in (
            ("FACTORYMIND_UI_OPERATOR_TOKENS", settings.ui_operator_tokens),
            ("FACTORYMIND_UI_APPROVER_TOKENS", settings.ui_approver_tokens),
            ("FACTORYMIND_APPROVAL_SECRET", settings.approval_secret),
            ("FACTORYMIND_MES_URL", settings.mes_url),
            ("FACTORYMIND_MES_AGENT_TOKEN", settings.mes_agent_token),
        )
        if not value
    ]
    if missing:
        raise ValueError(f"live console needs {', '.join(missing)}")
    demo_values = {DEMO_OPERATOR_TOKEN, DEMO_APPROVER_TOKEN}
    tokens = [*settings.ui_operator_tokens.values(), *settings.ui_approver_tokens.values()]
    if any(t.get_secret_value() in demo_values or not t.get_secret_value() for t in tokens):
        raise ValueError("live console refuses empty or demo bearer tokens")
    secret = settings.approval_secret
    if secret is None or secret.get_secret_value() == DEMO_APPROVAL_SECRET.get_secret_value():
        raise ValueError("live console refuses the demo approval secret")
    return ConsoleCredentials(
        operators=settings.ui_operator_tokens,
        approvers=settings.ui_approver_tokens,
        approval_secret=secret,
        demo_defaults=False,
    )


def _match(tokens: Mapping[str, SecretStr], token: str | None) -> str | None:
    """The subject whose token equals ``token`` (constant-time per entry), else ``None``."""
    if not token:
        return None
    presented = token.encode("utf-8")
    subject: str | None = None
    for candidate, expected in tokens.items():
        if hmac.compare_digest(presented, expected.get_secret_value().encode("utf-8")):
            subject = candidate
    return subject


def operator_verifier(tokens: Mapping[str, SecretStr]) -> TokenVerifier:
    """Deny by default: only a configured operator token opens a console socket."""
    return lambda token: _match(tokens, token)


def approver_verifier(tokens: Mapping[str, SecretStr]) -> ApproverVerifier:
    """Configured approver tokens map to maintenance supervisors (``workorder:approve``)."""

    def verify(token: str | None) -> Principal | None:
        subject = _match(tokens, token)
        if subject is None:
            return None
        return Principal(subject=subject, scopes=ROLE_SCOPES["maintenance_supervisor"])

    return verify


# --------------------------------------------------------------------------- runtime wiring


class _Runtime:
    """Mutable holder the lifespan fills; the app's callbacks read it per request.

    Not a Pydantic boundary model: it holds live resources and never crosses a module.
    """

    def __init__(self) -> None:
        self.graph: Graph | None = None
        self.audit: AuditSink | None = None
        self.checkpointer: CheckpointerKind = "memory"
        self.tap: LiveSpanTap | None = None


class _RuntimeAudit:
    """Audit sink that forwards to the lifespan's sink; fails closed before startup."""

    def __init__(self, runtime: _Runtime) -> None:
        self._runtime = runtime

    def record(self, event: AuditEvent) -> None:
        if self._runtime.audit is None:
            raise RuntimeError("console audit sink is not open")
        self._runtime.audit.record(event)


def _proactor_loop() -> bool:
    if sys.platform != "win32":
        return False
    return isinstance(asyncio.get_running_loop(), asyncio.ProactorEventLoop)


async def open_checkpointer(
    stack: AsyncExitStack, settings: ConsoleSettings, harness: HarnessSettings
) -> tuple[BaseCheckpointSaver[Any], CheckpointerKind]:
    memory = InMemorySaver(serde=checkpoint_serializer())
    choice = settings.ui_checkpointer
    if choice == "auto" and settings.ui_mode == "live":
        choice = "postgres"
    if choice == "memory":
        return memory, "memory"
    if _proactor_loop():
        detail = (
            "psycopg's async driver cannot run on Windows' Proactor loop; start uvicorn with "
            "--reload (selector loop) to use Postgres"
        )
        if choice == "postgres":
            raise RuntimeError(detail)
        _log.warning("%s. Using the in-memory checkpointer.", detail)
        return memory, "memory"
    try:
        saver = await asyncio.wait_for(
            stack.enter_async_context(postgres_checkpointer(harness.database_url)),
            timeout=POSTGRES_CONNECT_TIMEOUT_S,
        )
    except Exception as exc:
        if choice == "postgres":
            raise
        _log.warning("Postgres checkpointer unavailable (%s); using in-memory.", type(exc).__name__)
        return memory, "memory"
    return saver, "postgres"


def _demo_telemetry(path: Path) -> Path:
    if not path.exists():
        write_jsonl(generate_readings(n_machines=5, hours=8, seed=42), path)
    return path


def build_deps(
    settings: ConsoleSettings, harness: HarnessSettings, secret: SecretStr
) -> tuple[WorkflowDeps, AuditSink]:
    """Models, retriever and MCP tool callers for the mode, plus the approval audit sink."""
    telemetry_server = build_telemetry_server(
        TelemetryStore(_demo_telemetry(settings.telemetry_path))
    )
    telemetry = FastMCPToolCaller(lambda: Client(telemetry_server), server="telemetry")
    client: LLMClient
    embedder: Embedder
    if settings.ui_mode == "demo":
        client = DemoLLMClient()
        light, frontier = DEMO_LIGHT_MODEL, DEMO_FRONTIER_MODEL
        qdrant = QdrantClient(location=":memory:")
        embedder = HashingEmbedder(seed=42)
        db = MesDatabase(settings.demo_mes_db_path)
        audit: AuditSink = SqliteAuditSink(db)
        mes_server = build_mes_server(
            db=db, approval_secret=secret, audit=audit, resolver=lambda: DEMO_AGENT
        )
        mes = FastMCPToolCaller(lambda: Client(mes_server), server="mes_dispatch")
    else:
        client = LiteLLMClient()
        light, frontier = harness.light_model, harness.frontier_model
        qdrant = QdrantClient(url=harness.qdrant_url)
        embedder = FastEmbedEmbedder(harness.embedding_model, harness.embedding_cache_dir)
        # Approval decisions land in the same audit_log the MES server writes.
        audit = SqliteAuditSink(MesDatabase(McpSettings().mes_db_path))
        url, token = settings.mes_url, settings.mes_agent_token
        if url is None or token is None:  # resolve_credentials already enforced this
            raise ValueError("live console needs FACTORYMIND_MES_URL and _MES_AGENT_TOKEN")
        mes = FastMCPToolCaller(
            lambda: Client(url, auth=token.get_secret_value()), server="mes_dispatch"
        )
    retriever = HybridRetriever(qdrant, embedder, harness.qdrant_sop_collection)
    retriever.index(load_sop_chunks(harness.sop_dir))
    deps = WorkflowDeps(
        router=ModelRouter(client, light_model=light, frontier_model=frontier),
        retriever=retriever,
        telemetry=telemetry,
        mes=mes,
    )
    return deps, audit


def build_console_app(
    settings: ConsoleSettings | None = None,
    harness: HarnessSettings | None = None,
    *,
    tracing: bool = True,
) -> FastAPI:
    settings = settings or ConsoleSettings()
    harness = harness or HarnessSettings()
    creds = resolve_credentials(settings)
    runtime = _Runtime()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if tracing:
            configure_tracing()
        # Without Phoenix export (tests) the tap still needs a provider, but no OTLP exporter.
        runtime.tap = live_span_tap(
            None if tracing else TracingSettings(factorymind_tracing_enabled=False)
        )
        async with AsyncExitStack() as stack:
            saver, kind = await open_checkpointer(stack, settings, harness)
            deps, audit = await asyncio.to_thread(
                build_deps, settings, harness, creds.approval_secret
            )
            runtime.graph = build_workflow(deps, saver)
            runtime.audit = audit
            runtime.checkpointer = kind
            _log.info("Command Center ready (%s mode, %s checkpointer)", settings.ui_mode, kind)
            try:
                yield
            finally:
                runtime.graph = None
                runtime.audit = None
        if tracing:
            shutdown_tracing()

    def engine_factory(_subject: str, session_id: str) -> ConversationEngine:
        if runtime.graph is None:
            raise RuntimeError("console is not started")
        return GraphEngine(runtime.graph, session_id, tap=runtime.tap)

    def console() -> ConsoleConfig:
        demo = settings.ui_mode == "demo" and creds.demo_defaults
        return ConsoleConfig(
            mode=settings.ui_mode,
            phoenix_url=settings.phoenix_ui_url,
            checkpointer=runtime.checkpointer,
            demo_operator_token=DEMO_OPERATOR_TOKEN if demo else None,
            demo_approver_token=DEMO_APPROVER_TOKEN if demo else None,
            light_model=(
                f"{DEMO_LIGHT_MODEL} (stands in for {harness.light_model})"
                if settings.ui_mode == "demo"
                else harness.light_model
            ),
            frontier_model=(
                f"{DEMO_FRONTIER_MODEL} (stands in for {harness.frontier_model})"
                if settings.ui_mode == "demo"
                else harness.frontier_model
            ),
            scenarios=SCENARIOS,
        )

    app = create_app(
        engine_factory,
        operator_verifier(creds.operators),
        approvals=ApprovalGate(
            verifier=approver_verifier(creds.approvers),
            secret=creds.approval_secret,
            audit=_RuntimeAudit(runtime),
        ),
        console=console,
        lifespan=lifespan,
    )
    app.title = "FactoryMind Operator & Trace Command Center"
    return app


#: ``uvicorn factorymind.streaming.console_app:app``
app: Final[FastAPI] = build_console_app()
