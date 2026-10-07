"""Feedback regressions: past mistakes that must never come back."""

from __future__ import annotations

from typing import Any

from qa_platform.evaluation.common import clip, run_cases
from qa_platform.evaluation.datasets import Dataset, RagCase
from qa_platform.evaluation.metrics.answer import evaluate_rag_answer
from qa_platform.evaluation.metrics.retrieval import evaluate_retrieval
from qa_platform.evaluation.models import CaseResult, SuiteResult


def run_feedback(
    dataset: Dataset, cases: list[RagCase], retriever: Any, service: Any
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
        if case.answerable:
            metrics += evaluate_retrieval(retriever.retrieve(case.question), case.expected_chunks)
        output = {
            "answer": clip(ans.answer),
            "abstained": ans.abstained,
            "cited": [c.source for c in ans.citations],
        }
        return CaseResult(case.id, metrics, output, run_id=ans.run_id)

    return run_cases("feedback", dataset, cases, one)
