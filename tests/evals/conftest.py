"""Eval-suite configuration: offline DeepEval, benchmark report at session end."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.evals.metrics import RECORDS, write_benchmark

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_GRPC_LOGGING", "NO")

BENCHMARK_PATH = Path(
    os.environ.get(
        "FACTORYMIND_BENCHMARK_PATH",
        Path(__file__).resolve().parents[2] / "data" / "out" / "evals" / "benchmark.json",
    )
)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if RECORDS:
        write_benchmark(BENCHMARK_PATH)
