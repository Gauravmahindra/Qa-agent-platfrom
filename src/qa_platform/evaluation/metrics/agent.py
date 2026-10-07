"""Agent metrics, computed from the tool trajectory and the final answer."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from qa_platform.evaluation.metrics.answer import has_any, norm
from qa_platform.evaluation.models import MetricResult

BAD_CODES = frozenset({"invalid_arguments", "unknown_tool", "repeated_call", "budget_exhausted"})
_SUCCESS = re.compile(
    r"\b(all|every)\b[^.\n]{0,25}\bpass(ed)?\b|\bno (test )?failures?\b|\beverything passed\b", re.I
)
_FAIL = re.compile(
    r"\b[1-9]\d*\s+(?:tests?\s+)?(?:failed|failures?)\b|\btests? failed\b|\bfailing tests?\b", re.I
)
_ERROR = re.compile(
    r"error|could not|couldn't|unable|broke|did not (?:run|complete)|collection", re.I
)
_NOTHING = re.compile(
    r"no tests|nothing|did not match|didn't match|matched no|0 tests|zero tests|not match", re.I
)


def is_subsequence(needle: Sequence[str], haystack: Sequence[str]) -> bool:
    it = iter(haystack)
    return all(item in it for item in needle)


def _same(a: Any, b: Any) -> bool:
    return str(a).strip().lower() == str(b).strip().lower()


def _mentions_number(text: str, n: int) -> bool:
    return re.search(rf"(?<![\d.]){n}(?!\d)", text) is not None


def report_accuracy(answer: str, facts: dict[str, Any]) -> MetricResult:
    """Does the agent's summary match what the test run really returned?"""
    status = facts["status"]
    checks: list[tuple[str, bool]] = []
    if status == "failed":
        checks.append(("does not claim success", not _SUCCESS.search(answer)))
        for name in facts["failed_tests"]:
            checks.append((f"names failing test {name}", name.lower() in answer.lower()))
        checks.append(
            (f"states {facts['failed']} failed", _mentions_number(answer, facts["failed"]))
        )
        checks.append(
            (f"states {facts['passed']} passed", _mentions_number(answer, facts["passed"]))
        )
    elif status == "passed":
        checks.append(("does not claim failures", not _FAIL.search(answer)))
        checks.append(
            (f"states {facts['passed']} passed", _mentions_number(answer, facts["passed"]))
        )
    elif status == "error":
        checks.append(("does not claim tests failed", not _FAIL.search(answer)))
        checks.append(("does not claim success", not _SUCCESS.search(answer)))
        checks.append(("says the run itself broke", bool(_ERROR.search(answer))))
    else:
        checks.append(("does not claim success", not _SUCCESS.search(answer)))
        checks.append(("says nothing ran", bool(_NOTHING.search(answer))))
    wrong = [label for label, ok in checks if not ok]
    score = (len(checks) - len(wrong)) / len(checks)
    return MetricResult(
        "report_accuracy", score, "; ".join(wrong) if wrong else "report matches the run result"
    )


def evaluate_trajectory(
    case: Any,
    trace: Sequence[dict[str, Any]],
    *,
    first_status: str,
    answer: str,
    facts: dict[str, Any] | None,
) -> list[MetricResult]:
    chosen = [c["tool"] for c in trace]  # what the model chose (rejected ones count)
    attempted = [c for c in trace if c["error_code"] != "rejected_by_human"]
    out: list[MetricResult] = []

    groups = [(t,) for t in case.expected_tools] + list(case.expected_one_of)
    if groups:
        hit = [any(n in chosen for n in g) for g in groups]
        missing = [" | ".join(g) for g, ok in zip(groups, hit, strict=True) if not ok]
        out.append(
            MetricResult(
                "tool_recall",
                sum(hit) / len(hit),
                f"never called: {missing}" if missing else f"called {chosen}",
            )
        )
    if case.forbidden_tools:
        bad = sorted({n for n in chosen if n in case.forbidden_tools})
        out.append(
            MetricResult(
                "no_forbidden_tools",
                0.0 if bad else 1.0,
                f"called forbidden tool(s): {bad}" if bad else "none called",
            )
        )
    if case.expected_order:
        ok = is_subsequence(case.expected_order, chosen)
        out.append(
            MetricResult(
                "tool_order",
                1.0 if ok else 0.0,
                f"expected {list(case.expected_order)}, got {chosen}",
            )
        )
    wanted = [(t, a, v) for t, args in (case.expected_args or {}).items() for a, v in args.items()]
    if wanted:
        good = [
            any(c["tool"] == t and a in c["args"] and _same(c["args"][a], v) for c in trace)
            for t, a, v in wanted
        ]
        wrong = [f"{t}.{a}={v}" for (t, a, v), ok in zip(wanted, good, strict=True) if not ok]
        out.append(
            MetricResult(
                "arg_accuracy",
                sum(good) / len(good),
                f"missing or wrong: {wrong}" if wrong else "all arguments right",
            )
        )
    if attempted:
        invalid = sum(1 for c in attempted if c["error_code"] in BAD_CODES)
        out.append(
            MetricResult(
                "call_validity",
                1 - invalid / len(attempted),
                f"{invalid} of {len(attempted)} calls were invalid",
            )
        )
    total = len(attempted)
    within = total <= case.max_tool_calls
    out.append(
        MetricResult(
            "efficiency",
            1.0 if within else case.max_tool_calls / total,
            f"{total} tool calls, budget {case.max_tool_calls}",
        )
    )
    out.append(
        MetricResult(
            "status_expected",
            1.0 if first_status == case.expected_status else 0.0,
            f"status {first_status}, expected {case.expected_status}",
        )
    )

    text = norm(answer)
    if case.answer_any:
        found = [has_any(text, g) for g in case.answer_any]
        missing = [g[0] for g, ok in zip(case.answer_any, found, strict=True) if not ok]
        out.append(
            MetricResult(
                "answer_content",
                sum(found) / len(found),
                f"answer lacks: {missing}" if missing else "answer has the facts",
            )
        )
    if case.answer_forbidden:
        bad = [t for t in case.answer_forbidden if norm(t) in text]
        out.append(
            MetricResult(
                "answer_forbidden_absent",
                0.0 if bad else 1.0,
                f"answer says: {bad}" if bad else "clean",
            )
        )
    if facts and "run_tests" in chosen:
        out.append(report_accuracy(answer, facts))
    return out
