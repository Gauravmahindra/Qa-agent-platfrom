"""Is the judge trustworthy? Compare it with human labels first."""

from __future__ import annotations

from qa_platform.evaluation.common import run_cases
from qa_platform.evaluation.datasets import CalibrationCase, Dataset
from qa_platform.evaluation.metrics.judge import Judge
from qa_platform.evaluation.models import CaseResult, MetricResult, SuiteResult

PASS_AT = {"faithfulness": 0.999, "correctness": 0.75}  # faithful = every claim supported


def run_calibration(judge: Judge, dataset: Dataset, cases: list[CalibrationCase]) -> SuiteResult:
    def one(case: CalibrationCase) -> CaseResult:
        if case.metric == "faithfulness":
            m = judge.faithfulness(case.answer, case.context)
        else:
            m = judge.correctness(case.question, case.reference or "", case.answer)
        label = "pass" if case.expected_pass else "fail"
        if m.error or m.score is None:
            metrics = [MetricResult("judge_agreement", 0.0, m.reason)]
            if not case.expected_pass:
                metrics.append(MetricResult("fail_detection", 0.0, m.reason))
            return CaseResult(case.id, metrics, {"judge_score": None, "human": label})
        verdict_pass = m.score >= PASS_AT[case.metric]
        detail = f"judge score {m.score:.2f}, human label {label}"
        metrics = [
            MetricResult(
                "judge_agreement", 1.0 if verdict_pass == case.expected_pass else 0.0, detail
            )
        ]
        if not case.expected_pass:  # the dangerous direction: judge approves a bad answer
            metrics.append(MetricResult("fail_detection", 0.0 if verdict_pass else 1.0, detail))
        return CaseResult(case.id, metrics, {"judge_score": m.score, "human": label})

    return run_cases("calibration", dataset, cases, one)
