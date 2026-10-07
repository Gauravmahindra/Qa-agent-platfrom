from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from qa_platform.core.redaction import sanitize
from qa_platform.evaluation.gates import GateReport
from qa_platform.evaluation.models import SuiteResult
from qa_platform.evaluation.paths import REPORTS

MAX_FAILING_SHOWN = 20


def _f(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def render(result: SuiteResult, gate: GateReport) -> str:
    lines = [
        f"== {result.suite}  dataset={result.dataset}@{result.dataset_version}"
        f"  cases={len(result.cases)} ==",
        f"{'metric':<26}{'mean':>6}{'n':>4}{'pass%':>7}{'min':>6}{'base':>6}  status",
    ]
    for r in gate.rows:
        rate = "-" if r.pass_rate is None else f"{r.pass_rate * 100:.0f}%"
        note = f"  ({r.note})" if r.note else ""
        lines.append(
            f"{r.metric:<26}{_f(r.mean):>6}{r.n:>4}{rate:>7}{_f(r.mean_min):>6}"
            f"{_f(r.baseline):>6}  {r.status}{note}"
        )
    if gate.failing_cases:
        lines.append("\nCases below their threshold:")
        lines += [f"  - {line}" for line in gate.failing_cases[:MAX_FAILING_SHOWN]]
        extra = len(gate.failing_cases) - MAX_FAILING_SHOWN
        if extra > 0:
            lines.append(f"  ... and {extra} more (see the JSON report)")
    lines += [f"\nWARNING: {w}" for w in gate.warnings]
    lines.append(f"\nGATE: {'PASSED' if gate.passed else 'FAILED'}")
    return "\n".join(lines)


def write_report(result: SuiteResult, gate: GateReport, root: Path = REPORTS) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    path = root / f"{result.suite}-{stamp}.json"
    payload = {
        "suite": result.suite,
        "dataset": result.dataset,
        "dataset_version": result.dataset_version,
        "config": result.config,
        "passed": gate.passed,
        "means": {k: round(v, 4) for k, v in result.means().items()},
        "gate": [asdict(r) for r in gate.rows],
        "warnings": gate.warnings,
        "failing_cases": gate.failing_cases,
        "cases": [
            {
                "id": c.case_id,
                "run_id": c.run_id,
                "error": c.error,
                "duration_s": c.duration_s,
                "metrics": [
                    {"name": m.name, "score": m.score, "reason": m.reason} for m in c.metrics
                ],
                "output": sanitize(c.output, 2000),
            }
            for c in result.cases
        ],
    }
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path
