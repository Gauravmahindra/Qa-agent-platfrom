"""Gathers what the quality report needs: eval reports on disk plus traces in the database."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from qa_platform.evaluation.paths import REPORTS
from qa_platform.storage import repository as repo

EXPECTED_SUITES = (
    "execution",
    "calibration",
    "retrieval",
    "rag",
    "agent",
    "feedback",
    "generation",
)
IGNORED_CODES = frozenset({"rejected_by_human"})  # a person said no: not a tool failure


@dataclass
class QualityData:
    generated_at: str
    window_hours: int
    suites: dict[str, dict[str, Any]] = field(default_factory=dict)
    executions: dict[str, Any] = field(default_factory=dict)
    tool_failures: list[dict[str, Any]] = field(default_factory=list)
    llm_usage: dict[str, Any] = field(default_factory=dict)


def load_eval_reports(root: Path) -> dict[str, dict[str, Any]]:
    """The newest report per suite. File names end in a sortable timestamp."""
    latest: dict[str, dict[str, Any]] = {}
    if not root.is_dir():
        return latest
    for path in sorted(root.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            latest[data["suite"]] = {**data, "_file": path.name}
        except (ValueError, KeyError, OSError):
            continue
    return latest


def summarize_executions(runs: list[Any]) -> dict[str, Any]:
    by_status: dict[str, int] = {}
    failures: list[dict[str, Any]] = []
    for run in runs:  # newest first
        out = run.output or {}
        status = out.get("status", run.status)
        by_status[status] = by_status.get(status, 0) + 1
        if status != "passed" and len(failures) < 10:
            failures.append(
                {
                    "run": run.id[:8],
                    "status": status,
                    "failed_tests": list(out.get("failed_tests", []))[:5],
                }
            )
    return {"runs": len(runs), "by_status": by_status, "recent_failures": failures}


def summarize_tool_failures(spans: list[Any], agent_runs: list[Any]) -> list[dict[str, Any]]:
    rows: dict[tuple[str, str, str], dict[str, Any]] = {}

    def bump(tool: str, reason: str, source: str, run_id: str) -> None:
        entry = rows.setdefault(
            (tool, reason, source),
            {
                "tool": tool,
                "reason": reason,
                "source": source,
                "count": 0,
                "example_run": run_id[:8],
            },
        )
        entry["count"] += 1

    for span in spans:
        bump(span.name, (span.error or "unknown")[:90], "span", span.run_id)
    for run in agent_runs:
        for item in (run.output or {}).get("failed_calls", []):
            tool, _, code = str(item).partition(":")
            if code not in IGNORED_CODES:
                bump(tool, code or "unknown", "agent", run.id)
    return sorted(rows.values(), key=lambda r: -r["count"])


def collect(since_hours: int = 24, eval_dir: Path = REPORTS) -> QualityData:
    since = datetime.now(UTC) - timedelta(hours=since_hours)
    runs = repo.runs_since(since, kinds=("test_execution", "agent_task"))
    return QualityData(
        generated_at=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        window_hours=since_hours,
        suites=load_eval_reports(eval_dir),
        executions=summarize_executions([r for r in runs if r.kind == "test_execution"]),
        tool_failures=summarize_tool_failures(
            repo.failed_spans_since(since, "tool"), [r for r in runs if r.kind == "agent_task"]
        ),
        llm_usage=repo.llm_usage_since(since),
    )
