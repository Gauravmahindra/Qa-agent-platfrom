"""Plain data objects for evaluation results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MetricResult:
    name: str
    score: float | None  # 0..1. None = not applicable
    reason: str = ""
    error: bool = False  # the judge itself failed (not a quality problem)

    def __post_init__(self) -> None:
        if self.score is not None:
            self.score = max(0.0, min(1.0, float(self.score)))

    @classmethod
    def skipped(cls, name: str, reason: str = "not applicable") -> MetricResult:
        return cls(name, None, reason)


@dataclass
class CaseResult:
    case_id: str
    metrics: list[MetricResult] = field(default_factory=list)
    output: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    run_id: str | None = None  # open it with: cli trace <run_id>
    duration_s: float = 0.0

    def score(self, name: str) -> float | None:
        for metric in self.metrics:
            if metric.name == name:
                return metric.score
        return None


@dataclass
class SuiteResult:
    suite: str
    dataset: str
    dataset_version: str
    cases: list[CaseResult]
    config: dict[str, Any] = field(default_factory=dict)

    def metric_names(self) -> list[str]:
        names: list[str] = []
        for case in self.cases:
            for metric in case.metrics:
                if metric.name not in names:
                    names.append(metric.name)
        return names

    def scores(self, metric: str) -> list[float]:
        return [s for c in self.cases if (s := c.score(metric)) is not None]

    def means(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for name in self.metric_names():
            values = self.scores(name)
            if values:
                out[name] = sum(values) / len(values)
        return out
