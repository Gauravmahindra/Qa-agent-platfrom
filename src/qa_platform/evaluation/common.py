"""Shared case loop: one failing case never stops the suite and never disappears."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

from qa_platform.core.logging import get_logger
from qa_platform.evaluation.datasets import Dataset
from qa_platform.evaluation.models import CaseResult, MetricResult, SuiteResult

log = get_logger(__name__)
T = TypeVar("T")


def clip(text: str, limit: int = 800) -> str:
    return text if len(text) <= limit else text[:limit] + "..."


def run_cases(
    suite: str,
    dataset: Dataset,
    cases: Sequence[T],
    fn: Callable[[T], CaseResult],
    config: dict[str, Any] | None = None,
) -> SuiteResult:
    results: list[CaseResult] = []
    for index, case in enumerate(cases, start=1):
        started = time.perf_counter()
        try:
            result = fn(case)
            result.metrics.append(MetricResult("run_ok", 1.0))
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"[:300]
            result = CaseResult(case.id, error=message)  # type: ignore[attr-defined]
            result.metrics.append(MetricResult("run_ok", 0.0, message))
        result.duration_s = round(time.perf_counter() - started, 2)
        log.info(
            "eval_case",
            suite=suite,
            n=f"{index}/{len(cases)}",
            case=result.case_id,
            seconds=result.duration_s,
            error=result.error,
        )
        results.append(result)
    return SuiteResult(suite, dataset.name, dataset.version, results, dict(config or {}))
