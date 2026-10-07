"""All database reads and writes live here. Nothing else touches SQL."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from sqlalchemy import func, select

from qa_platform.core.redaction import sanitize
from qa_platform.core.settings import get_settings
from qa_platform.storage.db import session_scope
from qa_platform.storage.models import (
    EvalResultRecord,
    EvalRunRecord,
    FeedbackRecord,
    LearningCheckRecord,
    LearningItemRecord,
    RunRecord,
    SpanRecord,
    new_id,
    utcnow,
)

RATINGS = ("accept", "reject", "correct")


# ------------------------------------------------------------------- reporting
def runs_since(
    since: datetime, kinds: Sequence[str] | None = None, limit: int = 1000
) -> list[RunRecord]:
    stmt = (
        select(RunRecord)
        .where(RunRecord.started_at >= since)
        .order_by(RunRecord.started_at.desc())
        .limit(limit)
    )
    if kinds:
        stmt = stmt.where(RunRecord.kind.in_(list(kinds)))
    with session_scope() as s:
        return list(s.scalars(stmt).all())


def failed_spans_since(since: datetime, kind: str = "tool", limit: int = 1000) -> list[SpanRecord]:
    stmt = (
        select(SpanRecord)
        .where(
            SpanRecord.kind == kind, SpanRecord.status == "failed", SpanRecord.started_at >= since
        )
        .order_by(SpanRecord.started_at.desc())
        .limit(limit)
    )
    with session_scope() as s:
        return list(s.scalars(stmt).all())


def llm_usage_since(since: datetime) -> dict[str, float]:
    stmt = select(
        func.count(SpanRecord.id),
        func.coalesce(func.sum(SpanRecord.tokens_in), 0),
        func.coalesce(func.sum(SpanRecord.tokens_out), 0),
        func.avg(SpanRecord.duration_ms),
    ).where(SpanRecord.kind == "llm", SpanRecord.started_at >= since)
    with session_scope() as s:
        calls, tokens_in, tokens_out, avg_ms = s.execute(stmt).one()
    return {
        "calls": int(calls),
        "tokens_in": int(tokens_in),
        "tokens_out": int(tokens_out),
        "avg_ms": float(avg_ms or 0.0),
    }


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


# -------------------------------------------------------------- learning loop
def get_feedback(id_prefix: str) -> FeedbackRecord | None:
    stmt = (
        select(FeedbackRecord)
        .where(FeedbackRecord.id.startswith(id_prefix))
        .order_by(FeedbackRecord.created_at.desc())
        .limit(1)
    )
    with session_scope() as s:
        return s.scalars(stmt).first()


def get_run(run_id: str) -> RunRecord | None:
    with session_scope() as s:
        return s.get(RunRecord, run_id)


def create_learning_item(feedback_id: str, action: str, payload: Any) -> str:
    """Payload is stored exactly as approved: it was validated before it got here."""
    item_id = new_id()
    with session_scope() as s:
        s.add(
            LearningItemRecord(id=item_id, feedback_id=feedback_id, action=action, payload=payload)
        )
    return item_id


def list_learning_items(
    status: str | None = None, action: str | None = None, feedback_id: str | None = None
) -> list[LearningItemRecord]:
    stmt = select(LearningItemRecord).order_by(LearningItemRecord.created_at)
    if status:
        stmt = stmt.where(LearningItemRecord.status == status)
    if action:
        stmt = stmt.where(LearningItemRecord.action == action)
    if feedback_id:
        stmt = stmt.where(LearningItemRecord.feedback_id == feedback_id)
    with session_scope() as s:
        return list(s.scalars(stmt).all())


def get_learning_item(id_prefix: str) -> LearningItemRecord | None:
    stmt = select(LearningItemRecord).where(LearningItemRecord.id.startswith(id_prefix)).limit(1)
    with session_scope() as s:
        return s.scalars(stmt).first()


def update_learning_item(item_id: str, status: str) -> None:
    with session_scope() as s:
        item = s.get(LearningItemRecord, item_id)
        if item is None:
            raise ValueError(f"learning item '{item_id}' not found")
        item.status = status
        if status == "released":
            item.released_at = utcnow()


def save_check(staged_hash: str, passed: bool, with_rag: bool, report: Any) -> str:
    check_id = new_id()
    with session_scope() as s:
        s.add(
            LearningCheckRecord(
                id=check_id,
                staged_hash=staged_hash,
                passed=passed,
                with_rag=with_rag,
                report=_clean(report),
            )
        )
    return check_id


def latest_check(staged_hash: str) -> LearningCheckRecord | None:
    stmt = (
        select(LearningCheckRecord)
        .where(LearningCheckRecord.staged_hash == staged_hash)
        .order_by(LearningCheckRecord.created_at.desc())
        .limit(1)
    )
    with session_scope() as s:
        return s.scalars(stmt).first()


def eval_trend(name: str, metric: str, limit: int = 10) -> list[tuple[Any, str | None, float]]:
    """(started_at, git_sha, average score) per eval run, oldest first."""
    stmt = (
        select(EvalRunRecord.started_at, EvalRunRecord.git_sha, func.avg(EvalResultRecord.score))
        .join(EvalResultRecord, EvalResultRecord.eval_run_id == EvalRunRecord.id)
        .where(
            EvalRunRecord.name == name,
            EvalResultRecord.metric == metric,
            EvalResultRecord.score.is_not(None),
        )
        .group_by(EvalRunRecord.id)
        .order_by(EvalRunRecord.started_at.desc())
        .limit(limit)
    )
    with session_scope() as s:
        rows = [(r[0], r[1], float(r[2])) for r in s.execute(stmt).all()]
    return list(reversed(rows))
