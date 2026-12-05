"""Deterministic DeepEval metrics (no LLM judge) and the benchmark recorder.

Every eval case goes through ``evaluate``: each metric is measured, the score is recorded for
the benchmark report (``data/out/evals/benchmark.json``), then ``deepeval.assert_test`` enforces
the thresholds.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from deepeval.evaluate.evaluate import assert_test
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase
from pydantic import BaseModel, ConfigDict, Field

Tier = Literal["tier1_model", "tier2_agent", "tier3_harness"]


class _DeterministicMetric(BaseMetric):
    """Base for exact, reproducible metrics. Subclasses implement ``score_case``."""

    metric_name = "deterministic"

    def __init__(self, threshold: float = 1.0) -> None:
        self.required_score = threshold
        self.threshold = threshold
        self.async_mode = False
        self.include_reason = True

    def score_case(self, test_case: LLMTestCase) -> tuple[float, str]:
        raise NotImplementedError

    def measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        score, reason = self.score_case(test_case)
        self.score, self.reason = score, reason
        self.success = score >= self.required_score
        return score

    async def a_measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)

    @property
    def __name__(self) -> str:
        return self.metric_name


class ExactMatchMetric(_DeterministicMetric):
    """``actual_output == expected_output`` (routing decisions, trajectories)."""

    metric_name = "ExactMatch"

    def score_case(self, test_case: LLMTestCase) -> tuple[float, str]:
        ok = test_case.actual_output == test_case.expected_output
        return (
            (1.0, "match")
            if ok
            else (
                0.0,
                f"expected {test_case.expected_output!r}, got {test_case.actual_output!r}",
            )
        )


class ChecklistMetric(_DeterministicMetric):
    """Fraction of named invariants that hold (``metadata["checks"]: dict[str, bool]``)."""

    metric_name = "Checklist"

    def score_case(self, test_case: LLMTestCase) -> tuple[float, str]:
        checks: Mapping[str, bool] = (test_case.metadata or {})["checks"]
        if not checks:
            return 0.0, "no checks"
        failed = [name for name, ok in checks.items() if not ok]
        score = (len(checks) - len(failed)) / len(checks)
        return score, ("all checks hold" if not failed else f"failed: {', '.join(failed)}")


# ------------------------------------------------------------------------------- recording


class EvalRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tier: Tier
    suite: str
    case: str
    metric: str
    score: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    passed: bool


RECORDS: list[EvalRecord] = []


def evaluate(
    tier: Tier,
    suite: str,
    case: str,
    test_case: LLMTestCase,
    metrics: Sequence[_DeterministicMetric],
) -> None:
    for metric in metrics:
        score = metric.measure(test_case)
        RECORDS.append(
            EvalRecord(
                tier=tier,
                suite=suite,
                case=case,
                metric=metric.metric_name,
                score=score,
                threshold=metric.required_score,
                passed=metric.is_successful(),
            )
        )
    judged: list[BaseMetric] = list(metrics)
    assert_test(test_case, judged, run_async=False)


def checklist(
    tier: Tier, suite: str, case: str, checks: Mapping[str, bool], *, description: str
) -> None:
    """Shorthand: score a dict of named invariants as one DeepEval test case."""
    evaluate(
        tier,
        suite,
        case,
        LLMTestCase(
            input=description, actual_output=json.dumps(checks), metadata={"checks": dict(checks)}
        ),
        [ChecklistMetric()],
    )


def write_benchmark(path: Path) -> dict[str, Any]:
    """Aggregate per tier/suite and write the benchmark report used by the README and CI."""
    suites: dict[tuple[str, str], list[EvalRecord]] = {}
    for r in RECORDS:
        suites.setdefault((r.tier, r.suite), []).append(r)
    rows = [
        {
            "tier": tier,
            "suite": suite,
            "cases": len({r.case for r in recs}),
            "mean_score": round(sum(r.score for r in recs) / len(recs), 4),
            "pass_rate": round(sum(r.passed for r in recs) / len(recs), 4),
        }
        for (tier, suite), recs in sorted(suites.items())
    ]
    report = {"suites": rows, "records": [r.model_dump() for r in RECORDS]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
