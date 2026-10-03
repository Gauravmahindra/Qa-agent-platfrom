"""All database reads and writes live here. Nothing else touches SQL."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select

from qa_platform.core.redaction import sanitize
from qa_platform.core.settings import get_settings
from qa_platform.storage.db import session_scope
from qa_platform.storage.models import (
    EvalResultRecord,
    EvalRunRecord,
    FeedbackRecord,
    RunRecord,
    SpanRecord,
    new_id,
    utcnow,
)

RATINGS = ("accept", "reject", "correct")


def _clean(value: Any) -> Any:
    """Redaction happens HERE, at the storage boundary."""
    return sanitize(value, get_settings().trace_max_chars)


# ------------------------------------------------------------------ runs
def create_run(run_id: str, kind: str, input: Any, tags: list[str] | None, config: Any) -> None:
    with session_scope() as s:
        s.add(RunRecord(id=run_id, kind=kind, input=_clean(input), tags=tags or [], config=config))


def finish_run(
    run_id: str, status: str, output: Any, error: str | None, duration_ms: float
) -> None:
    with session_scope() as s:
        run = s.get(RunRecord, run_id)
        if run:
            run.status = status
            run.output = _clean(output)
            run.error = _clean(error) if error else None
            run.finished_at = utcnow()
            run.duration_ms = duration_ms


def list_runs(limit: int = 20, kind: str | None = None) -> list[RunRecord]:
    stmt = select(RunRecord).order_by(RunRecord.started_at.desc()).limit(limit)
    if kind:
        stmt = stmt.where(RunRecord.kind == kind)
    with session_scope() as s:
        return list(s.scalars(stmt).all())


def find_run(id_prefix: str) -> RunRecord | None:
    stmt = (
        select(RunRecord)
        .where(RunRecord.id.startswith(id_prefix))
        .order_by(RunRecord.started_at.desc())
        .limit(1)
    )
    with session_scope() as s:
        return s.scalars(stmt).first()


# ----------------------------------------------------------------- spans
def start_span(
    span_id: str,
    run_id: str,
    parent_id: str | None,
    kind: str,
    name: str,
    input: Any,
    model: str | None = None,
) -> None:
    with session_scope() as s:
        s.add(
            SpanRecord(
                id=span_id,
                run_id=run_id,
                parent_id=parent_id,
                kind=kind,
                name=name[:120],
                input=_clean(input),
                model=model,
            )
        )


def finish_span(
    span_id: str,
    status: str,
    output: Any,
    error: str | None,
    duration_ms: float,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
    model: str | None = None,
) -> None:
    with session_scope() as s:
        span = s.get(SpanRecord, span_id)
        if span:
            span.status = status
            span.output = _clean(output)
            span.error = _clean(error) if error else None
            span.duration_ms = duration_ms
            span.tokens_in = tokens_in
            span.tokens_out = tokens_out
            if model:
                span.model = model


def get_spans(run_id: str) -> list[SpanRecord]:
    stmt = select(SpanRecord).where(SpanRecord.run_id == run_id).order_by(SpanRecord.started_at)
    with session_scope() as s:
        return list(s.scalars(stmt).all())


# -------------------------------------------------------------- feedback
def add_feedback(
    run_id: str, rating: str, comment: str | None = None, correction: str | None = None
) -> str:
    if rating not in RATINGS:
        raise ValueError(f"rating must be one of {RATINGS}, got '{rating}'")
    fid = new_id()
    with session_scope() as s:
        s.add(
            FeedbackRecord(
                id=fid,
                run_id=run_id,
                rating=rating,
                comment=_clean(comment),
                correction=_clean(correction),
            )
        )
    return fid


def review_feedback(feedback_id: str, approve: bool) -> None:
    """Only approved feedback may influence the system (Phase 9)."""
    with session_scope() as s:
        fb = s.get(FeedbackRecord, feedback_id)
        if fb is None:
            raise ValueError(f"feedback '{feedback_id}' not found")
        fb.review_status = "approved" if approve else "rejected"
        fb.reviewed_at = utcnow()


def list_feedback(review_status: str | None = None) -> list[FeedbackRecord]:
    stmt = select(FeedbackRecord).order_by(FeedbackRecord.created_at.desc())
    if review_status:
        stmt = stmt.where(FeedbackRecord.review_status == review_status)
    with session_scope() as s:
        return list(s.scalars(stmt).all())


# ------------------------------------------------------------ evaluation
def create_eval_run(
    name: str,
    dataset: str,
    dataset_version: str | None = None,
    git_sha: str | None = None,
    config: Any = None,
) -> str:
    eid = new_id()
    with session_scope() as s:
        s.add(
            EvalRunRecord(
                id=eid,
                name=name,
                dataset=dataset,
                dataset_version=dataset_version,
                git_sha=git_sha,
                config=config,
            )
        )
    return eid


def add_eval_results(eval_run_id: str, results: list[dict[str, Any]]) -> None:
    with session_scope() as s:
        for r in results:
            s.add(
                EvalResultRecord(
                    eval_run_id=eval_run_id,
                    case_id=r["case_id"],
                    metric=r["metric"],
                    score=r.get("score"),
                    threshold=r.get("threshold"),
                    passed=bool(r.get("passed", False)),
                    reason=_clean(r.get("reason")),
                    details=_clean(r.get("details")),
                )
            )


def finish_eval_run(eval_run_id: str, status: str) -> None:
    with session_scope() as s:
        run = s.get(EvalRunRecord, eval_run_id)
        if run:
            run.status = status
            run.finished_at = utcnow()


def eval_summary(eval_run_id: str) -> dict[str, dict[str, float]]:
    """metric -> {avg_score, pass_rate, cases}."""
    stmt = select(EvalResultRecord).where(EvalResultRecord.eval_run_id == eval_run_id)
    with session_scope() as s:
        rows = list(s.scalars(stmt).all())
    by_metric: dict[str, list[EvalResultRecord]] = {}
    for row in rows:
        by_metric.setdefault(row.metric, []).append(row)
    summary = {}
    for metric, items in by_metric.items():
        scores = [r.score for r in items if r.score is not None]
        summary[metric] = {
            "avg_score": sum(scores) / len(scores) if scores else 0.0,
            "pass_rate": sum(r.passed for r in items) / len(items),
            "cases": float(len(items)),
        }
    return summary
