"""Retrieval metrics: did the right chunks come back, and how high?"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from qa_platform.evaluation.models import MetricResult


def chunk_matches(chunk: Any, spec: dict[str, str]) -> bool:
    if chunk.source != spec["source"]:
        return False
    needle = spec.get("contains")
    if not needle:
        return True
    needle = needle.lower()
    return needle in chunk.text.lower() or needle in chunk.heading.lower()


def evaluate_retrieval(
    chunks: Sequence[Any], expected: Sequence[dict[str, str]]
) -> list[MetricResult]:
    if not expected:
        return []
    relevant = [any(chunk_matches(c, e) for e in expected) for c in chunks]
    covered = [any(chunk_matches(c, e) for c in chunks) for e in expected]
    first = next((i for i, r in enumerate(relevant, start=1) if r), None)

    hits, precisions = 0, []
    for rank, is_relevant in enumerate(relevant, start=1):
        if is_relevant:
            hits += 1
            precisions.append(hits / rank)

    missing = [
        e.get("contains") or e["source"] for e, ok in zip(expected, covered, strict=True) if not ok
    ]
    where = f"first relevant chunk at rank {first}" if first else "no relevant chunk retrieved"
    return [
        MetricResult("hit_at_k", 1.0 if first else 0.0, where),
        MetricResult(
            "recall_at_k",
            sum(covered) / len(expected),
            f"missing: {missing}" if missing else "all expected chunks found",
        ),
        MetricResult("mrr", 1.0 / first if first else 0.0, where),
        MetricResult(
            "context_precision",
            sum(precisions) / len(precisions) if precisions else 0.0,
            f"{hits} of {len(chunks)} retrieved chunks were relevant",
        ),
    ]
