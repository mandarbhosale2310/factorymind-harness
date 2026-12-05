"""telemetry_rca: bounded retry on transient faults, graceful degradation on exhaustion."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from factorymind.graph.workflow import RetryPolicy, awaiting_approval, build_workflow, start_run
from tests.backends import checkpointer_factory
from tests.faults import TelemetryFault
from tests.harness import REQUEST, Harness, thread


@pytest.mark.parametrize(
    "policy",
    [
        {"attempts": 0},
        {"timeout_s": 0},
        {"backoff_s": -1},
    ],
)
def test_retry_policy_rejects_invalid_values(policy: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="invalid retry policy"):
        RetryPolicy(**policy)  # type: ignore[arg-type]


async def test_transient_tool_error_is_retried(make_harness: Callable[..., Harness]) -> None:
    fault = TelemetryFault("tool_error", times=1)
    h = make_harness(telemetry_middleware=[fault])
    async with checkpointer_factory("hermetic")() as saver:
        graph = build_workflow(h.deps, saver)
        tid = thread()
        state = await start_run(graph, tid, REQUEST)
        assert await awaiting_approval(graph, tid)
    assert fault.calls == 2
    assert state.tool_retries == 1
    assert state.degraded == ()
    assert state.rca is not None


async def test_exhausted_retries_degrade_and_run_continues(
    make_harness: Callable[..., Harness],
) -> None:
    fault = TelemetryFault("tool_error")  # every call fails
    h = make_harness(telemetry_middleware=[fault])
    async with checkpointer_factory("hermetic")() as saver:
        graph = build_workflow(h.deps, saver)
        tid = thread()
        state = await start_run(graph, tid, REQUEST)
        assert await awaiting_approval(graph, tid)  # still reaches the HITL gate
    assert fault.calls == 3
    assert state.degraded == ("telemetry_rca",)
    assert state.tool_retries == 2
    assert state.rca is None  # never fabricated
    assert state.anomaly_report is None
    assert state.sop_answer is not None
    assert state.work_order_draft is not None
    assert state.visits == ("telemetry_rca", "sop_rag", "mes_dispatch")
    assert state.terminated is None
    assert h.db.count_work_orders() == 0


async def test_malformed_payload_is_not_retried(make_harness: Callable[..., Harness]) -> None:
    fault = TelemetryFault("malformed_payload")
    h = make_harness(telemetry_middleware=[fault])
    async with checkpointer_factory("hermetic")() as saver:
        state = await start_run(build_workflow(h.deps, saver), thread(), REQUEST)
    assert fault.calls == 1
    assert state.degraded == ("telemetry_rca",)
    assert state.tool_retries == 0
    assert state.rca is None
    assert state.error is not None
    assert "malformed payload from detect_anomalies" in state.error


async def test_timeout_is_retried(make_harness: Callable[..., Harness]) -> None:
    fault = TelemetryFault("timeout", times=1, hang_s=5.0)
    h = make_harness(
        telemetry_middleware=[fault],
        retry=RetryPolicy(attempts=2, timeout_s=1.0, backoff_s=0.0),
    )
    async with checkpointer_factory("hermetic")() as saver:
        state = await start_run(build_workflow(h.deps, saver), thread(), REQUEST)
    assert fault.calls == 2
    assert state.tool_retries == 1
    assert state.rca is not None
