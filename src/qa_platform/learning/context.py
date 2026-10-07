"""Shows a reviewer what happened in the run behind a piece of feedback."""

from __future__ import annotations

from typing import Any

from qa_platform.storage import repository as repo
from qa_platform.storage.models import FeedbackRecord


def describe_feedback(fb: FeedbackRecord) -> dict[str, Any]:
    info: dict[str, Any] = {
        "feedback_id": fb.id,
        "rating": fb.rating,
        "comment": fb.comment,
        "correction": fb.correction,
        "review_status": fb.review_status,
        "run_id": fb.run_id,
        "run_kind": None,
    }
    run = repo.get_run(fb.run_id)
    if run is None:
        return info
    info["run_kind"] = run.kind
    given, out = run.input or {}, run.output or {}
    if run.kind == "rag_query":
        retrieved: list[str] = []
        for sp in repo.get_spans(run.id):
            if sp.kind == "retrieval" and isinstance(sp.output, dict):
                retrieved = [
                    f"{r.get('source')} > {r.get('heading')}" for r in sp.output.get("results", [])
                ]
        info.update(
            question=given.get("question"),
            answer=out.get("answer"),
            abstained=out.get("abstained"),
            warnings=out.get("warnings"),
            cited=out.get("sources"),
            retrieved=retrieved,
        )
    elif run.kind == "agent_task":
        info.update(
            task=given.get("task"),
            status=out.get("status"),
            tools=out.get("tools"),
            answer=out.get("answer"),
        )
    return info
