"""Execution accuracy: does the platform report what really happened?"""

from __future__ import annotations

from typing import Any

from qa_platform.evaluation.models import MetricResult

COUNTS = ("total", "passed", "failed", "errors", "skipped")


def evaluate_execution(expected: dict[str, Any], result: Any) -> list[MetricResult]:
    out = [
        MetricResult(
            "status_match",
            1.0 if result.status == expected["status"] else 0.0,
            f"status {result.status}, expected {expected['status']}",
        )
    ]
    wanted = [k for k in COUNTS if k in expected]
    if wanted:
        wrong = [
            f"{k}: got {getattr(result, k)}, expected {expected[k]}"
            for k in wanted
            if getattr(result, k) != expected[k]
        ]
        out.append(
            MetricResult(
                "counts_match",
                (len(wanted) - len(wrong)) / len(wanted),
                "; ".join(wrong) if wrong else "counts match",
            )
        )
    if "failed_tests" in expected:
        actual = {c.nodeid for c in result.cases if c.status in ("failed", "error")}
        same = actual == set(expected["failed_tests"])
        out.append(
            MetricResult(
                "failed_tests_match",
                1.0 if same else 0.0,
                "same failing tests"
                if same
                else f"got {sorted(actual)}, expected {expected['failed_tests']}",
            )
        )
    if "note_contains" in expected:
        ok = expected["note_contains"].lower() in (result.note or "").lower()
        out.append(MetricResult("note_ok", 1.0 if ok else 0.0, f"note was: {result.note}"))
    return out
