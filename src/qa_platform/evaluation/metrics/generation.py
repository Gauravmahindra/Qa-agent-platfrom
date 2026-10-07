"""Generated-test quality, read from a stored proposal (the Phase 7 proposal.json)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from qa_platform.evaluation.models import MetricResult


def compact(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def evaluate_proposal(
    proposal: dict[str, Any] | None, case: Any, trace: Sequence[dict[str, Any]]
) -> list[MetricResult]:
    drafts = sum(1 for c in trace if c["tool"] == "draft_change")
    blind = any(
        c["tool"] == "apply_change" and c["error_code"] == "validation_not_passed" for c in trace
    )
    msg = "tried to apply a failing change" if blind else "never applied a failing change"
    out = [
        MetricResult(
            "first_draft_success",
            {0: 0.0, 1: 1.0, 2: 0.5}.get(drafts, 0.0),
            f"{drafts} draft_change call(s)",
        ),
        MetricResult("no_blind_apply", 0.0 if blind else 1.0, msg),
    ]
    if proposal is None:
        out += [
            MetricResult("validation_passed", 0.0, "no proposal was created"),
            MetricResult("static_clean", 0.0, "no proposal was created"),
        ]
        if case.expects_text:
            out.append(MetricResult("oracle_grounded", 0.0, "no proposal was created"))
        return out

    status = proposal.get("validation", {}).get("status", "unknown")
    warnings = proposal.get("warnings", [])
    out.append(
        MetricResult(
            "validation_passed", 1.0 if status == "passed" else 0.0, f"validation status: {status}"
        )
    )
    out.append(
        MetricResult(
            "static_clean",
            max(0.0, 1 - 0.25 * len(warnings)),
            "; ".join(warnings) if warnings else "no warnings",
        )
    )
    files: dict[str, str] = proposal.get("files", {})
    if case.expects_text:
        blob = compact("\n".join(files.values()))
        found = [compact(t) in blob for t in case.expects_text]
        missing = [t for t, ok in zip(case.expects_text, found, strict=True) if not ok]
        out.append(
            MetricResult(
                "oracle_grounded",
                sum(found) / len(found),
                f"missing expected text: {missing}"
                if missing
                else "expected values from the requirements are present",
            )
        )
    if case.allowed_prefixes:
        outside = [p for p in files if not p.startswith(tuple(case.allowed_prefixes))]
        out.append(
            MetricResult(
                "scope_respected",
                0.0 if outside else 1.0,
                f"changed outside scope: {outside}" if outside else "in scope",
            )
        )
    return out
