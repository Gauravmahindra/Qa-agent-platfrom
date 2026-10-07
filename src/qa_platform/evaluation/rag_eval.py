from __future__ import annotations

from typing import Any

from qa_platform.evaluation.common import clip, run_cases
from qa_platform.evaluation.datasets import Dataset, RagCase
from qa_platform.evaluation.metrics.answer import evaluate_rag_answer
from qa_platform.evaluation.metrics.judge import Judge
from qa_platform.evaluation.models import CaseResult, MetricResult, SuiteResult


def run_rag(
    dataset: Dataset, cases: list[RagCase], service: Any, judge: Judge | None = None
) -> SuiteResult:
    def one(case: RagCase) -> CaseResult:
        ans = service.ask(case.question)
        metrics = evaluate_rag_answer(
            case,
            answer=ans.answer,
            abstained=ans.abstained,
            cited_sources=[c.source for c in ans.citations],
            warnings=ans.warnings,
        )
        if judge is not None and case.answerable and not ans.abstained:
            context = [c.text for c in ans.retrieved]
            judged = [
                judge.faithfulness(ans.answer, context),
                judge.relevancy(case.question, ans.answer),
            ]
            if case.reference_answer:
                judged.append(judge.correctness(case.question, case.reference_answer, ans.answer))
            metrics += judged
            broken = any(m.error for m in judged)
            metrics.append(
                MetricResult(
                    "judge_ok",
                    0.0 if broken else 1.0,
                    "judge output unusable" if broken else "judge ok",
                )
            )
        output = {
            "answer": clip(ans.answer),
            "abstained": ans.abstained,
            "cited": [c.source for c in ans.citations],
            "warnings": ans.warnings,
        }
        return CaseResult(case.id, metrics, output, run_id=ans.run_id)

    return run_cases("rag", dataset, cases, one)
