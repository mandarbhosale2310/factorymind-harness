"""Render ``data/out/evals/benchmark.json`` as a Markdown table.

uv run python -m tests.evals.report [path]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tests.evals.conftest import BENCHMARK_PATH

_TIER_LABEL = {
    "tier1_model": "1 · Model",
    "tier2_agent": "2 · Agent",
    "tier3_harness": "3 · Harness",
}


def render(path: Path = BENCHMARK_PATH) -> str:
    report = json.loads(path.read_text(encoding="utf-8"))
    lines = [
        "| Tier | Suite | Cases | Mean score | Pass rate |",
        "|---|---|---:|---:|---:|",
    ]
    for row in report["suites"]:
        lines.append(
            f"| {_TIER_LABEL.get(row['tier'], row['tier'])} | `{row['suite']}` | {row['cases']} "
            f"| {row['mean_score']:.2f} | {row['pass_rate']:.0%} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(Path(sys.argv[1]) if len(sys.argv) > 1 else BENCHMARK_PATH))
