"""Thresholds, quality gates and baseline comparison."""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qa_platform.core.errors import EvaluationError
from qa_platform.evaluation.models import SuiteResult
from qa_platform.evaluation.paths import BASELINES, THRESHOLDS


@dataclass(frozen=True)
class Threshold:
    case_min: float = 1.0  # a case passes this metric at or above this score
    mean_min: float | None = None  # the suite gate: mean must reach this


@dataclass
class MetricGate:
    metric: str
    mean: float | None
    n: int
    pass_rate: float | None
    case_min: float | None
    mean_min: float | None
    baseline: float | None
    status: str  # PASS | FAIL | INFO | SKIP | IGNORED
    note: str = ""


@dataclass
class GateReport:
    suite: str
    rows: list[MetricGate]
    failing_cases: list[str]
    warnings: list[str]

    @property
    def passed(self) -> bool:
        return not any(r.status == "FAIL" for r in self.rows)


def load_thresholds(
    path: Path = THRESHOLDS,
) -> tuple[dict[str, dict[str, Threshold]], float]:
    if not path.is_file():
        raise EvaluationError(f"Thresholds file not found: {path}")
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise EvaluationError(f"{path}: {exc}") from None
    tolerance = float(data.get("baseline", {}).get("tolerance", 0.05))
    suites: dict[str, dict[str, Threshold]] = {}
    for suite, metrics in data.items():
        if suite == "baseline":
            continue
        if not isinstance(metrics, dict):
            raise EvaluationError(f"{path}: [{suite}] must be a table of metrics")
        suites[suite] = {
            name: Threshold(
                float(cfg.get("case_min", 1.0)),
                float(cfg["mean_min"]) if "mean_min" in cfg else None,
            )
            for name, cfg in metrics.items()
        }
    return suites, tolerance


def load_baseline(suite: str, root: Path = BASELINES) -> dict[str, Any] | None:
    path = root / f"{suite}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def save_baseline(result: SuiteResult, root: Path = BASELINES) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{result.suite}.json"
    payload = {
        "suite": result.suite,
        "dataset_version": result.dataset_version,
        "means": {k: round(v, 4) for k, v in result.means().items()},
        "config": result.config,
        "created_at": datetime.now(UTC).isoformat(),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def evaluate_gate(
    result: SuiteResult,
    thresholds: dict[str, Threshold],
    *,
    tolerance: float = 0.05,
    baseline: dict[str, Any] | None = None,
    ignore: frozenset[str] = frozenset(),
) -> GateReport:
    limits = {"run_ok": Threshold(1.0, 1.0), **thresholds}
    warnings: list[str] = []
    base_means: dict[str, float] = {}
    if baseline:
        if baseline.get("dataset_version") == result.dataset_version:
            base_means = baseline.get("means", {})
        else:
            warnings.append(
                "baseline was recorded on a different dataset version: regression check skipped"
            )

    rows: list[MetricGate] = []
    failing: list[str] = []
    for metric in result.metric_names():
        scores = result.scores(metric)
        th = limits.get(metric)
        if not scores:
            rows.append(MetricGate(metric, None, 0, None, None, None, None, "SKIP"))
            continue
        mean = sum(scores) / len(scores)
        pass_rate = sum(s >= th.case_min for s in scores) / len(scores) if th else None
        base = base_means.get(metric)
        status, note = "INFO", ""
        if metric in ignore:
            status, note = "IGNORED", "judge not calibrated: reported only"
        else:
            if th and th.mean_min is not None:
                status = "PASS" if mean >= th.mean_min else "FAIL"
                note = "" if status == "PASS" else f"mean below {th.mean_min:.2f}"
            if base is not None and mean < base - tolerance:
                status = "FAIL"
                note = (note + "; " if note else "") + f"regressed from baseline {base:.2f}"
        rows.append(
            MetricGate(
                metric,
                mean,
                len(scores),
                pass_rate,
                th.case_min if th else None,
                th.mean_min if th else None,
                base,
                status,
                note,
            )
        )
        if th and metric not in ignore:
            for case in result.cases:
                score = case.score(metric)
                if score is not None and score < th.case_min:
                    why = next((m.reason for m in case.metrics if m.name == metric), "")
                    failing.append(
                        f"{case.case_id}: {metric}={score:.2f} ({why}) run={case.run_id or '-'}"
                    )
    return GateReport(result.suite, rows, failing, warnings)
