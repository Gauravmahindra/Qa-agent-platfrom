"""Compares production (control) with production + a staged change (candidate)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from qa_platform.core.errors import LearningError
from qa_platform.evaluation.datasets import Dataset, RagCase
from qa_platform.evaluation.models import SuiteResult
from qa_platform.evaluation.rag_eval import run_rag
from qa_platform.evaluation.retrieval_eval import run_retrieval

RETRIEVAL_METRICS = ("hit_at_k", "recall_at_k", "mrr", "context_precision")
RAG_METRICS = (
    "answerable_answered",
    "unanswerable_abstained",
    "must_include",
    "must_not_include",
    "citation_valid",
    "citation_source_correct",
)
STRICT_STAGED = (
    "hit_at_k",
    "recall_at_k",
    "answerable_answered",
    "unanswerable_abstained",
    "must_include",
    "must_not_include",
    "citation_source_correct",
)
_DS = Dataset("check", "-", [])


@dataclass
class Stack:
    retriever: Any
    rag: Any | None = None


Builder = Callable[[], tuple[Stack, Stack, Callable[[], None]]]


@dataclass
class CheckReport:
    passed: bool
    with_rag: bool
    suites: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    def improved(self, tolerance: float = 0.05) -> list[str]:
        out = []
        for label, pair in self.suites.items():
            for metric, cand in pair["candidate"].items():
                ctl = pair["control"].get(metric)
                if metric != "run_ok" and ctl is not None and cand > ctl + tolerance:
                    out.append(f"{label}.{metric}")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "with_rag": self.with_rag,
            "suites": self.suites,
            "failures": self.failures,
        }

    def render(self) -> str:
        lines = ["control = production now, candidate = production + the change", ""]
        for label, pair in self.suites.items():
            lines.append(f"{label}")
            for metric in pair["candidate"]:
                if metric == "run_ok":
                    continue
                ctl = pair["control"].get(metric)
                cand = pair["candidate"][metric]
                before = "-" if ctl is None else f"{ctl:.2f}"
                lines.append(f"  {metric:<26}{before:>6} -> {cand:.2f}")
        if self.failures:
            lines += ["", "Blocking problems:"] + [f"  - {f}" for f in self.failures]
        gained = self.improved()
        if gained:
            lines += ["", f"Improved: {gained}"]
        lines += [
            "",
            "NOTE: the datasets are small, so differences under the tolerance are noise.",
            f"CHECK: {'PASSED' if self.passed else 'FAILED'}",
        ]
        return "\n".join(lines)


def _regressions(
    label: str,
    control: dict[str, float],
    candidate: dict[str, float],
    metrics: Sequence[str],
    tolerance: float,
) -> list[str]:
    out = [
        f"{label}: {m} fell from {control[m]:.2f} to {candidate[m]:.2f}"
        for m in metrics
        if m in control and m in candidate and candidate[m] < control[m] - tolerance
    ]
    if candidate.get("run_ok", 1.0) < 1.0:
        out.append(f"{label}: some cases crashed on the candidate")
    return out


def _staged_failures(result: SuiteResult, staged_ids: set[str]) -> list[str]:
    out = []
    for case in result.cases:
        if case.case_id not in staged_ids:
            continue
        if case.error:
            out.append(f"{case.case_id}: crashed: {case.error}")
            continue
        out += [
            f"{case.case_id}: {m.name}={m.score:.2f} ({m.reason})"
            for m in case.metrics
            if m.name in STRICT_STAGED and m.score is not None and m.score < 1.0
        ]
    return out


def compare(
    control: Stack,
    candidate: Stack,
    *,
    golden: Sequence[RagCase],
    existing: Sequence[RagCase],
    staged: Sequence[RagCase],
    with_rag: bool,
    tolerance: float = 0.05,
    k: int = 5,
) -> CheckReport:
    if with_rag and (control.rag is None or candidate.rag is None):
        raise LearningError("--with-rag needs a RAG service on both sides")
    report = CheckReport(passed=True, with_rag=with_rag)
    staged_ids = {c.id for c in staged}

    for label, cases, strict in (
        ("golden", golden, False),
        ("feedback_existing", existing, False),
        ("feedback_staged", staged, True),
    ):
        answerable = [c for c in cases if c.answerable]
        runs: list[tuple[str, SuiteResult | None]] = []
        if answerable:
            ctl = run_retrieval(_DS, answerable, control.retriever, k)
            cand = run_retrieval(_DS, answerable, candidate.retriever, k)
            report.suites[f"{label}_retrieval"] = {
                "control": ctl.means(),
                "candidate": cand.means(),
            }
            runs.append(("retrieval", cand))
        if with_rag and cases:
            ctl = run_rag(_DS, list(cases), control.rag, None)
            cand = run_rag(_DS, list(cases), candidate.rag, None)
            report.suites[f"{label}_rag"] = {"control": ctl.means(), "candidate": cand.means()}
            runs.append(("rag", cand))
        for kind, cand_result in runs:
            pair = report.suites[f"{label}_{kind}"]
            if strict:
                report.failures += _staged_failures(cand_result, staged_ids)  # type: ignore[arg-type]
            else:
                metrics = RETRIEVAL_METRICS if kind == "retrieval" else RAG_METRICS
                report.failures += _regressions(
                    f"{label} {kind}", pair["control"], pair["candidate"], metrics, tolerance
                )
    report.passed = not report.failures
    return report


def run_comparison(builder: Builder, **kwargs: Any) -> CheckReport:
    control, candidate, close = builder()
    try:
        return compare(control, candidate, **kwargs)
    finally:
        close()
