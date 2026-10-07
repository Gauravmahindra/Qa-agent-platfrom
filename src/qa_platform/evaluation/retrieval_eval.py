from __future__ import annotations

from typing import Any

from qa_platform.evaluation.common import run_cases
from qa_platform.evaluation.datasets import Dataset, RagCase
from qa_platform.evaluation.metrics.retrieval import evaluate_retrieval
from qa_platform.evaluation.models import CaseResult, SuiteResult


def run_retrieval(
    dataset: Dataset, cases: list[RagCase], retriever: Any, k: int = 5
) -> SuiteResult:
    answerable = [c for c in cases if c.answerable]  # nothing to retrieve otherwise

    def one(case: RagCase) -> CaseResult:
        chunks = retriever.retrieve(case.question, top_k=k)
        retrieved = [f"{c.source} > {c.heading}" for c in chunks]
        return CaseResult(
            case.id, evaluate_retrieval(chunks, case.expected_chunks), {"retrieved": retrieved}
        )

    return run_cases("retrieval", dataset, answerable, one, {"k": k})
