"""Deterministic answer checks. No LLM, so they run anywhere and never drift."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from qa_platform.evaluation.models import MetricResult


def norm(text: str) -> str:
    return " ".join(text.lower().split())


def has_any(text_norm: str, alternatives: Iterable[str]) -> bool:
    return any(norm(a) in text_norm for a in alternatives)


def evaluate_rag_answer(
    case: Any,
    *,
    answer: str,
    abstained: bool,
    cited_sources: Sequence[str],
    warnings: Sequence[str],
) -> list[MetricResult]:
    text = norm(answer)
    out: list[MetricResult] = []
    if case.answerable:
        reason = "abstained on an answerable question" if abstained else "answered"
        out.append(MetricResult("answerable_answered", 0.0 if abstained else 1.0, reason))
    else:
        reason = (
            "refused correctly"
            if abstained
            else "answered with no evidence in the knowledge base (hallucination)"
        )
        out.append(MetricResult("unanswerable_abstained", 1.0 if abstained else 0.0, reason))

    if case.must_include:
        if abstained:
            out.append(MetricResult("must_include", 0.0, "no answer to check"))
        else:
            found = [has_any(text, group) for group in case.must_include]
            missing = [g[0] for g, ok in zip(case.must_include, found, strict=True) if not ok]
            msg = f"missing facts: {missing}" if missing else "all facts present"
            out.append(MetricResult("must_include", sum(found) / len(found), msg))
    if case.must_not_include:
        bad = [t for t in case.must_not_include if norm(t) in text]
        out.append(
            MetricResult(
                "must_not_include",
                0.0 if bad else 1.0,
                f"forbidden text present: {bad}" if bad else "clean",
            )
        )
    if case.answerable:
        if abstained:
            why = "no answer"
        elif not cited_sources:
            why = "no valid citations"
        else:
            why = "; ".join(warnings)
        out.append(MetricResult("citation_valid", 0.0 if why else 1.0, why or "cited, no warnings"))
        wanted = {c["source"] for c in case.expected_chunks}
        right = any(s in wanted for s in cited_sources)
        detail = f"cited {sorted(set(cited_sources))}, expected one of {sorted(wanted)}"
        out.append(MetricResult("citation_source_correct", 1.0 if right else 0.0, detail))
    return out
