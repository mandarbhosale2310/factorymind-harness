"""Shared pytest configuration."""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from data.synthetic_telemetry import generate_readings, write_jsonl
from factorymind.observability import TracingSettings, configure_tracing, shutdown_tracing
from factorymind.retrieval.hybrid_rag import HybridRetriever
from tests.backends import BACKENDS, CheckpointerFactory, checkpointer_factory
from tests.harness import Harness, build_harness, build_sop_retriever

# One in-memory exporter for the whole session: the global tracer provider can be set only once.
# Opt in to also exporting test traces to Phoenix (OTLP) with FACTORYMIND_TEST_EXPORT_OTLP=true;
# they land in the "factorymind-tests" project. Tests stay hermetic by default.
_SPANS = InMemorySpanExporter()
_EXPORT_OTLP = os.environ.get("FACTORYMIND_TEST_EXPORT_OTLP", "").lower() in {"1", "true", "yes"}
if _EXPORT_OTLP:
    configure_tracing(TracingSettings(phoenix_project_name="factorymind-tests"))
configure_tracing(TracingSettings(factorymind_tracing_enabled=False), exporter=_SPANS)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if _EXPORT_OTLP:
        shutdown_tracing()  # flush batched spans before the process exits


@pytest.fixture(scope="session")
def sop_retriever() -> HybridRetriever:
    return build_sop_retriever()


@pytest.fixture(scope="session")
def telemetry_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("telemetry") / "telemetry.jsonl"
    write_jsonl(generate_readings(n_machines=5, hours=1, interval_s=10, seed=7), path)
    return path


@pytest.fixture
def make_harness(
    tmp_path: Path, telemetry_path: Path, sop_retriever: HybridRetriever
) -> Callable[..., Harness]:
    """``make_harness(responder=..., tokens_per_call=..., retry=..., telemetry_middleware=...)``"""

    def factory(**overrides: Any) -> Harness:
        overrides.setdefault("telemetry_path", telemetry_path)
        return build_harness(workdir=tmp_path, retriever=sop_retriever, **overrides)

    return factory


@pytest.fixture(params=BACKENDS)
def checkpointers(request: pytest.FixtureRequest) -> CheckpointerFactory:
    """Parametrized over the hermetic and (``-m integration``) Postgres backends."""
    return checkpointer_factory(str(request.param))


@pytest.fixture
def spans() -> Iterator[InMemorySpanExporter]:
    """Captured spans, emptied before and after each test that asks for them."""
    _SPANS.clear()
    yield _SPANS
    _SPANS.clear()


if sys.platform == "win32":
    # Defined only on Windows: pytest-asyncio rejects a hook that returns None, so other
    # platforms must not register it at all and keep the default loop.

    def pytest_asyncio_loop_factories(
        config: pytest.Config, item: pytest.Item
    ) -> Mapping[str, Callable[[], asyncio.AbstractEventLoop]]:
        """psycopg's async driver cannot run on Windows' default Proactor loop."""
        return {"selector": asyncio.SelectorEventLoop}
