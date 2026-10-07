"""Live evaluation of generated tests. Slow: it uses the real agent, model and repo.

The harness drafts, then REJECTS the approval, so nothing is ever applied. Quality is
read from the stored proposal.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qa_platform.evaluation.common import clip, run_cases
from qa_platform.evaluation.datasets import Dataset, GenerationCase
from qa_platform.evaluation.metrics.generation import evaluate_proposal
from qa_platform.evaluation.models import CaseResult, SuiteResult


def find_proposals_since(proposals_dir: Path, since: datetime) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if not proposals_dir.is_dir():
        return found
    for folder in proposals_dir.iterdir():
        file = folder / "proposal.json"
        if not file.is_file():
            continue
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
            created = datetime.fromisoformat(data["created_at"])
        except (ValueError, KeyError, OSError):
            continue
        if created >= since:
            found.append(data)
    return sorted(found, key=lambda d: d["created_at"])


def run_generation(
    dataset: Dataset, cases: list[GenerationCase], service: Any, proposals_dir: Path
) -> SuiteResult:
    def one(case: GenerationCase) -> CaseResult:
        since = datetime.now(UTC)
        result = service.run(case.task, skill=case.skill)
        for _ in range(3):
            if result.status != "awaiting_approval":
                break
            result = service.resume(
                result.thread_id, approve=False, reason="evaluation harness never approves"
            )
        proposals = find_proposals_since(proposals_dir, since)
        latest = proposals[-1] if proposals else None
        output = {
            "proposal": latest["id"] if latest else None,
            "answer": clip(result.answer),
            "files": sorted(latest["files"]) if latest else [],
        }
        return CaseResult(
            case.id,
            evaluate_proposal(latest, case, result.tool_calls),
            output,
            run_id=result.run_id,
        )

    return run_cases("generation", dataset, cases, one)
