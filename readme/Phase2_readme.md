# Phase 2: Storage and Tracing

**Goal:** From now on, every run, LLM call, tool call, and retrieval is recorded with a trace ID[cite: 3]. Feedback and evaluation results get tables too[cite: 3]. We build this before RAG and agents because you can't debug, evaluate, or improve what you didn't record[cite: 3].

Phase 1 sketched a tree without an `observability/` package[cite: 3]. Tracing depends on both storage and LangChain, so it gets its own package[cite: 3].

---

## 1. Why this phase comes first

| Later Phase | What it needs from Phase 2 |
| :--- | :--- |
| **RAG** | See which chunks were retrieved for a bad answer[cite: 3] |
| **Agent** | Inspect every tool call and argument, and evaluate tool selection[cite: 3] |
| **Evaluation** | Store scores per case and compare runs over time[cite: 3] |
| **Learning loop** | Store human feedback and approve it before it influences the system[cite: 3] |
| **CI gates** | Compare this run's scores to the baseline[cite: 3] |

---

## 2. Design Decisions

| Decision | Choice | Why | Why not the alternative |
| :--- | :--- | :--- | :--- |
| **ORM** | SQLAlchemy 2.0[cite: 3] | Standard, typed, works with SQLite and Postgres[cite: 3] | **Raw SQL**: no portability, more boilerplate[cite: 3].<br>**Django ORM**: tied to Django[cite: 3]. |
| **Database** | SQLite in dev, Postgres in prod, chosen by `QAP_DATABASE_URL`[cite: 3] | Zero setup now, same code later[cite: 3] | **Files/JSON**: no concurrency or queries[cite: 3].<br>**Postgres only**: needs Docker just to start[cite: 3]. |
| **Tracing** | Custom tracer with OpenTelemetry-style structure (`run -> spans`)[cite: 3] | Free, no extra server, data in DB where evals can query it[cite: 3] | **Langfuse**: excellent, self-hostable (addable later as a callback)[cite: 3].<br>**LangSmith**: paid SaaS[cite: 3].<br>**OpenTelemetry now**: needs a collector and backend first[cite: 3]. |
| **Capturing LLM calls** | LangChain callback handler attached in the gateway[cite: 3] | Every model call is traced automatically; LangGraph tool/retriever calls will be too[cite: 3] | **Wrapping each call manually**: someone always forgets[cite: 3]. |
| **Run context** | `contextvars`[cite: 3] | Tracks current run/span without passing IDs everywhere; thread and async safe[cite: 3] | **Global variables**: break under concurrency[cite: 3]. |
| **Tracing failures** | Fail-open[cite: 3] | Database hiccups must never break user requests[cite: 3] | **Fail-closed**: observability becomes an outage cause[cite: 3]. |
| **Redaction** | At the storage boundary[cite: 3] | Nothing reaches the DB unsanitized; callers can't forget[cite: 3] | **Redacting in each caller**: easy to miss once[cite: 3]. |
| **Span writes** | Insert at start, update at end[cite: 3] | Crashes leave visible running spans[cite: 3] | **Buffer in memory**: fewer writes, but crashes lose traces[cite: 3]. |
| **Migrations** | Deferred to Phase 10 (Alembic before first deploy)[cite: 3] | Schema will change during development; delete `.data/qap.db` after model changes until then[cite: 3] | **Alembic now**: migration overhead for daily changing schemas[cite: 3]. |

---

## 3. Setup

```bash
source .venv/bin/activate
mkdir -p src/qa_platform/observability
touch src/qa_platform/observability/__init__.py
```

### Dependency updates (`pyproject.toml`)

```toml
dependencies = [
  "pydantic>=2.7",
  "pydantic-settings>=2.4",
  "structlog>=24.1",
  "httpx>=0.27",
  "langchain-core>=0.3",
  "langchain-ollama>=0.3",
  "sqlalchemy>=2.0",
]

[project.optional-dependencies]
openai-compatible = ["langchain-openai>=0.2"]
postgres = ["psycopg[binary]>=3.1"]
dev = ["pytest>=8", "pytest-cov>=5", "ruff>=0.6", "mypy>=1.11"]
```

```bash
pip install -e ".[dev]"
```

### Settings & Environment Variables

Add to `src/qa_platform/core/settings.py` inside `Settings`[cite: 3]:

```python
    tracing_enabled: bool = True
    trace_max_chars: int = 4000
```

Add to `.env.example` and `.env`[cite: 3]:

```bash
QAP_TRACING_ENABLED=true
QAP_TRACE_MAX_CHARS=4000                 # longer payloads are truncated before storing
```

---

## 4. Code Implementation

### `src/qa_platform/core/redaction.py`

```python
"""Makes any object safe to store: JSON-compatible, secrets masked, size-limited."""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

SENSITIVE_KEYS = (
    "password", "passwd", "secret", "token", "api_key", "apikey",
    "authorization", "cookie", "credential",
)
_PATTERNS = [
    (re.compile(r"(?i)bearer\s+[a-z0-9._\-]+"), "Bearer ***"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"), "sk-***"),
    (re.compile(r"(?i)\b(api[_-]?key|password|token)\s*[=:]\s*[^\s,;\"']+"), r"\1=***"),
]
MAX_DEPTH = 8
MAX_ITEMS = 50


def _is_sensitive(key: object) -> bool:
    k = str(key).lower()
    return any(s in k for s in SENSITIVE_KEYS)


def _clean_text(text: str, max_chars: int) -> str:
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    if len(text) > max_chars:
        return f"{text[:max_chars]}...[truncated {len(text) - max_chars} chars]"
    return text


def sanitize(obj: Any, max_chars: int = 4000, _depth: int = 0) -> Any:
    if _depth > MAX_DEPTH:
        return "<max depth>"
    if obj is None or isinstance(obj, bool | int | float):
        return obj
    if isinstance(obj, str):
        return _clean_text(obj, max_chars)
    if isinstance(obj, Mapping):
        return {
            str(k): "***" if _is_sensitive(k) else sanitize(v, max_chars, _depth + 1)
            for k, v in list(obj.items())[:MAX_ITEMS]
        }
    if isinstance(obj, list | tuple | set | frozenset):
        return [sanitize(v, max_chars, _depth + 1) for v in list(obj)[:MAX_ITEMS]]
    if hasattr(obj, "model_dump"):                      # pydantic models
        return sanitize(obj.model_dump(), max_chars, _depth + 1)
    if hasattr(obj, "content") and hasattr(obj, "type"):  # LangChain messages
        return {"type": obj.type, "content": sanitize(obj.content, max_chars, _depth + 1)}
    return _clean_text(str(obj), max_chars)
```

### `src/qa_platform/storage/models.py`

```python
"""Database tables. Plain SQLAlchemy 2.0 typed models."""
from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def new_id() -> str:
    return uuid.uuid4().hex


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class RunRecord(Base):
    """One top-level operation: a RAG query, an agent task, an eval run, a test run."""

    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    kind: Mapped[str] = mapped_column(String(40), index=True)
    status: Mapped[str] = mapped_column(String(20), default="running", index=True)
    input: Mapped[Any] = mapped_column(JSON, nullable=True)
    output: Mapped[Any] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    tags: Mapped[Any] = mapped_column(JSON, nullable=True)
    config: Mapped[Any] = mapped_column(JSON, nullable=True)   # model snapshot: reproducibility
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)


class SpanRecord(Base):
    """One step inside a run: an LLM call, tool call, retrieval or custom node."""

    __tablename__ = "spans"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    run_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("runs.id", ondelete="CASCADE"), index=True
    )
    parent_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    kind: Mapped[str] = mapped_column(String(20), index=True)   # llm | tool | retrieval | node
    name: Mapped[str] = mapped_column(String(120))
    status: Mapped[str] = mapped_column(String(20), default="running")
    input: Mapped[Any] = mapped_column(JSON, nullable=True)
    output: Mapped[Any] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    model: Mapped[str | None] = mapped_column(String(120), nullable=True)
    tokens_in: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tokens_out: Mapped[int | None] = mapped_column(Integer, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)


class FeedbackRecord(Base):
    """Human feedback on a run. Used by the learning loop (Phase 9)."""

    __tablename__ = "feedback"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    run_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("runs.id", ondelete="CASCADE"), index=True
    )
    rating: Mapped[str] = mapped_column(String(10))             # accept | reject | correct
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    correction: Mapped[str | None] = mapped_column(Text, nullable=True)
    review_status: Mapped[str] = mapped_column(String(10), default="pending", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class EvalRunRecord(Base):
    """One execution of an evaluation suite (Phase 8)."""

    __tablename__ = "eval_runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(80), index=True)
    dataset: Mapped[str] = mapped_column(String(120))
    dataset_version: Mapped[str | None] = mapped_column(String(40), nullable=True)
    git_sha: Mapped[str | None] = mapped_column(String(40), nullable=True)
    config: Mapped[Any] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="running")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class EvalResultRecord(Base):
    """One metric score for one test case in an eval run."""

    __tablename__ = "eval_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    eval_run_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("eval_runs.id", ondelete="CASCADE"), index=True
    )
    case_id: Mapped[str] = mapped_column(String(120), index=True)
    metric: Mapped[str] = mapped_column(String(80), index=True)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    threshold: Mapped[float | None] = mapped_column(Float, nullable=True)
    passed: Mapped[bool] = mapped_column(Boolean, default=False)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    details: Mapped[Any] = mapped_column(JSON, nullable=True)
```

### `src/qa_platform/storage/db.py`

```python
"""Engine and session handling. SQLite for dev, any SQLAlchemy URL for prod."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from qa_platform.core.settings import get_settings
from qa_platform.storage.models import Base


def _sqlite_pragmas(dbapi_conn: Any, _record: Any) -> None:
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")    # readers don't block the writer
    cursor.execute("PRAGMA foreign_keys=ON")     # SQLite ignores FKs unless asked
    cursor.close()


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    url = make_url(get_settings().database_url)
    kwargs: dict[str, Any] = {}
    is_sqlite = url.get_backend_name() == "sqlite"
    if is_sqlite:
        if url.database and url.database != ":memory:":
            Path(url.database).parent.mkdir(parents=True, exist_ok=True)
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_engine(url, pool_pre_ping=True, **kwargs)
    if is_sqlite:
        event.listen(engine, "connect", _sqlite_pragmas)
    return engine


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


@contextmanager
def session_scope() -> Iterator[Session]:
    """One transaction: commit on success, roll back on error, always close."""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db() -> None:
    Base.metadata.create_all(get_engine())


def reset_db_caches() -> None:
    """For tests: forget the engine so a new QAP_DATABASE_URL takes effect."""
    if get_engine.cache_info().currsize:
        get_engine().dispose()
    get_engine.cache_clear()
    get_session_factory.cache_clear()
```

### `src/qa_platform/storage/repository.py`

```python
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


def finish_run(run_id: str, status: str, output: Any, error: str | None, duration_ms: float) -> None:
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
    span_id: str, run_id: str, parent_id: str | None, kind: str, name: str,
    input: Any, model: str | None = None,
) -> None:
    with session_scope() as s:
        s.add(SpanRecord(
            id=span_id, run_id=run_id, parent_id=parent_id, kind=kind,
            name=name[:120], input=_clean(input), model=model,
        ))


def finish_span(
    span_id: str, status: str, output: Any, error: str | None, duration_ms: float,
    tokens_in: int | None = None, tokens_out: int | None = None, model: str | None = None,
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
        s.add(FeedbackRecord(
            id=fid, run_id=run_id, rating=rating,
            comment=_clean(comment), correction=_clean(correction),
        ))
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
    name: str, dataset: str, dataset_version: str | None = None,
    git_sha: str | None = None, config: Any = None,
) -> str:
    eid = new_id()
    with session_scope() as s:
        s.add(EvalRunRecord(
            id=eid, name=name, dataset=dataset, dataset_version=dataset_version,
            git_sha=git_sha, config=config,
        ))
    return eid


def add_eval_results(eval_run_id: str, results: list[dict[str, Any]]) -> None:
    with session_scope() as s:
        for r in results:
            s.add(EvalResultRecord(
                eval_run_id=eval_run_id,
                case_id=r["case_id"],
                metric=r["metric"],
                score=r.get("score"),
                threshold=r.get("threshold"),
                passed=bool(r.get("passed", False)),
                reason=_clean(r.get("reason")),
                details=_clean(r.get("details")),
            ))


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
```

### `src/qa_platform/observability/tracer.py`

```python
"""Run/span tracing through context managers.

    with start_run("rag_query", input={"q": "..."}) as run:
        with span("tool", "run_tests", input={...}) as sp:
            ...
            sp.set_output(result)
        run.set_output({"answer": "..."})

Rules: tracing never breaks the app (fail-open) and nothing is stored unsanitised.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import structlog

from qa_platform.core.logging import get_logger
from qa_platform.core.settings import get_settings
from qa_platform.storage import repository as repo
from qa_platform.storage.models import new_id

log = get_logger(__name__)

_run_id_var: ContextVar[str | None] = ContextVar("qap_run_id", default=None)
_span_id_var: ContextVar[str | None] = ContextVar("qap_span_id", default=None)


def current_run_id() -> str | None:
    return _run_id_var.get()


def current_span_id() -> str | None:
    return _span_id_var.get()


def safe_call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Runs a storage write. If tracing is off or the DB fails, log and carry on."""
    if not get_settings().tracing_enabled:
        return None
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        log.warning("trace_write_failed", fn=getattr(fn, "__name__", "?"), error=str(exc))
        return None


class ActiveRun:
    def __init__(self, run_id: str) -> None:
        self.id = run_id
        self._output: Any = None

    def set_output(self, output: Any) -> None:
        self._output = output


class ActiveSpan:
    def __init__(self, span_id: str) -> None:
        self.id = span_id
        self._output: Any = None
        self._model: str | None = None
        self._tokens_in: int | None = None
        self._tokens_out: int | None = None

    def set_output(self, output: Any) -> None:
        self._output = output

    def set_usage(self, model: str | None, tokens_in: int | None, tokens_out: int | None) -> None:
        self._model, self._tokens_in, self._tokens_out = model, tokens_in, tokens_out


def _config_snapshot() -> dict[str, str]:
    s = get_settings()
    return {
        "env": s.env,
        "llm": f"{s.llm_provider}/{s.llm_model}",
        "judge": f"{s.judge_provider or s.llm_provider}/{s.judge_model or s.llm_model}",
        "embedding": f"{s.embedding_provider}/{s.embedding_model}",
    }


@contextmanager
def start_run(
    kind: str, *, input: Any = None, tags: list[str] | None = None
) -> Iterator[ActiveRun]:
    active = ActiveRun(new_id())
    safe_call(repo.create_run, active.id, kind, input, tags, _config_snapshot())
    run_token = _run_id_var.set(active.id)
    span_token = _span_id_var.set(None)
    started = time.perf_counter()
    status, error = "succeeded", None
    try:
        with structlog.contextvars.bound_contextvars(run_id=active.id):  # every log line gets run_id
            yield active
    except Exception as exc:
        status, error = "failed", f"{type(exc).__name__}: {exc}"
        raise
    except BaseException:                      # Ctrl+C, task cancelled
        status = "cancelled"
        raise
    finally:
        duration = (time.perf_counter() - started) * 1000
        safe_call(repo.finish_run, active.id, status, active._output, error, duration)
        _run_id_var.reset(run_token)
        _span_id_var.reset(span_token)


@contextmanager
def span(kind: str, name: str, *, input: Any = None) -> Iterator[ActiveSpan]:
    active = ActiveSpan(new_id())
    run_id = current_run_id()
    if run_id is None:                         # no active run: do nothing
        yield active
        return
    safe_call(repo.start_span, active.id, run_id, current_span_id(), kind, name, input)
    token = _span_id_var.set(active.id)
    started = time.perf_counter()
    status, error = "succeeded", None
    try:
        yield active
    except Exception as exc:
        status, error = "failed", f"{type(exc).__name__}: {exc}"
        raise
    except BaseException:
        status = "cancelled"
        raise
    finally:
        duration = (time.perf_counter() - started) * 1000
        safe_call(
            repo.finish_span, active.id, status, active._output, error, duration,
            active._tokens_in, active._tokens_out, active._model,
        )
        _span_id_var.reset(token)
```

### `src/qa_platform/observability/langchain_handler.py`

```python
"""LangChain callback handler: records LLM, tool and retriever calls as spans.

Attached to every chat model in the gateway. With LangGraph (Phase 6) the same
handler also sees tool and retriever calls when passed through the run config.
Spans are only written while a run is active (start_run).
"""
from __future__ import annotations

import time
from functools import lru_cache
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from qa_platform.observability.tracer import current_run_id, current_span_id, safe_call
from qa_platform.storage import repository as repo


class TraceHandler(BaseCallbackHandler):
    raise_error = False        # a tracing bug must never crash the model call

    def __init__(self) -> None:
        self._open: dict[str, float] = {}

    # ---- helpers ----------------------------------------------------------
    def _begin(
        self, run_id: UUID, kind: str, name: str, payload: Any, model: str | None = None
    ) -> None:
        qa_run = current_run_id()
        sid = str(run_id)
        if qa_run is None or sid in self._open:      # no active run, or duplicate callback
            return
        self._open[sid] = time.perf_counter()
        safe_call(repo.start_span, sid, qa_run, current_span_id(), kind, name, payload, model)

    def _finish(
        self, run_id: UUID, status: str, output: Any = None, error: str | None = None,
        tokens_in: int | None = None, tokens_out: int | None = None,
    ) -> None:
        started = self._open.pop(str(run_id), None)
        if started is None:
            return
        duration = (time.perf_counter() - started) * 1000
        safe_call(
            repo.finish_span, str(run_id), status, output, error, duration, tokens_in, tokens_out
        )

    # ---- LLM --------------------------------------------------------------
    def on_chat_model_start(
        self, serialized: dict[str, Any] | None, messages: list[list[Any]], *, run_id: UUID,
        metadata: dict[str, Any] | None = None, **kwargs: Any,
    ) -> None:
        model = (metadata or {}).get("ls_model_name") or (serialized or {}).get("name")
        payload = {"messages": [{"role": m.type, "content": m.content} for m in messages[0]]}
        self._begin(run_id, "llm", model or "chat_model", payload, model)

    def on_llm_start(
        self, serialized: dict[str, Any] | None, prompts: list[str], *, run_id: UUID,
        metadata: dict[str, Any] | None = None, **kwargs: Any,
    ) -> None:
        model = (metadata or {}).get("ls_model_name") or (serialized or {}).get("name")
        self._begin(run_id, "llm", model or "llm", {"prompts": prompts}, model)

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        text, tool_calls, tin, tout = "", None, None, None
        try:
            gen = response.generations[0][0]
            text = gen.text
            msg = getattr(gen, "message", None)
            if msg is not None:
                calls = getattr(msg, "tool_calls", None) or []
                tool_calls = [{"name": c["name"], "args": c["args"]} for c in calls] or None
                usage = getattr(msg, "usage_metadata", None) or {}
                tin, tout = usage.get("input_tokens"), usage.get("output_tokens")
        except (IndexError, AttributeError):
            pass
        # tool_calls are stored so the agent's tool CHOICES can be evaluated later
        self._finish(run_id, "succeeded", {"text": text, "tool_calls": tool_calls}, None, tin, tout)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._finish(run_id, "failed", error=f"{type(error).__name__}: {error}")

    # ---- tools ------------------------------------------------------------
    def on_tool_start(
        self, serialized: dict[str, Any] | None, input_str: str, *, run_id: UUID, **kwargs: Any
    ) -> None:
        name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
        self._begin(run_id, "tool", name, kwargs.get("inputs") or input_str)

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._finish(run_id, "succeeded", output)

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._finish(run_id, "failed", error=f"{type(error).__name__}: {error}")

    # ---- retrieval --------------------------------------------------------
    def on_retriever_start(
        self, serialized: dict[str, Any] | None, query: str, *, run_id: UUID, **kwargs: Any
    ) -> None:
        self._begin(run_id, "retrieval", (serialized or {}).get("name") or "retriever", {"query": query})

    def on_retriever_end(self, documents: list[Any], *, run_id: UUID, **kwargs: Any) -> None:
        docs = [
            {"source": d.metadata.get("source"), "preview": d.page_content[:200]}
            for d in documents
        ]
        self._finish(run_id, "succeeded", {"documents": docs})

    def on_retriever_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._finish(run_id, "failed", error=f"{type(error).__name__}: {error}")


@lru_cache(maxsize=1)
def get_trace_handler() -> TraceHandler:
    return TraceHandler()
```

---

## 5. Gateway and CLI Integration

### `src/qa_platform/gateway/llm.py` Updates

Add tracing integration:

```python
from qa_platform.observability.langchain_handler import get_trace_handler


def _with_tracing(model: BaseChatModel) -> BaseChatModel:
    if get_settings().tracing_enabled and isinstance(model, BaseChatModel):
        existing = model.callbacks if isinstance(model.callbacks, list) else []
        model.callbacks = [*existing, get_trace_handler()]
    return model
```

Wrap return in `get_chat_model()`: `return _with_tracing(builder(spec))`[cite: 3].

### `src/qa_platform/cli.py` Replacement

```python
"""qa-platform CLI:  doctor | init-db | demo | runs | trace <run_id>"""
from __future__ import annotations

import argparse
import sys
import time

import httpx

from qa_platform.core.errors import QAPlatformError
from qa_platform.core.logging import configure_logging
from qa_platform.core.settings import get_settings
from qa_platform.gateway.llm import get_chat_model, get_embeddings
from qa_platform.observability.tracer import span, start_run
from qa_platform.storage import repository as repo
from qa_platform.storage.db import init_db


def _model_installed(wanted: str, installed: list[str]) -> bool:
    return any(wanted == n or (":" not in wanted and n.split(":")[0] == wanted) for n in installed)


def _check_ollama(models: list[str]) -> list[str]:
    s = get_settings()
    try:
        tags = httpx.get(f"{s.ollama_base_url}/api/tags", timeout=5).json()
    except Exception as exc:
        return [f"Ollama not reachable at {s.ollama_base_url} ({exc}). Run: ollama serve"]
    installed = [m["name"] for m in tags.get("models", [])]
    return [
        f"Model '{w}' not pulled. Run: ollama pull {w}"
        for w in models
        if not _model_installed(w, installed)
    ]


def doctor() -> int:
    s = get_settings()
    print(f"env={s.env}  llm={s.llm_provider}/{s.llm_model}  "
          f"judge={s.judge_provider or s.llm_provider}/{s.judge_model or s.llm_model}  "
          f"embeddings={s.embedding_provider}/{s.embedding_model}")

    problems: list[str] = []
    try:
        init_db()
        print(f"database : ok ({s.database_url})")
    except Exception as exc:
        problems.append(f"Database problem ({s.database_url}): {exc}")

    if "ollama" in (s.llm_provider, s.judge_provider, s.embedding_provider):
        needed = [s.embedding_model] if s.embedding_provider == "ollama" else []
        if s.llm_provider == "ollama":
            needed.append(s.llm_model)
        problems += _check_ollama(needed)
    if problems:
        print("\nProblems found:")
        for p in problems:
            print(f"  - {p}")
        return 1

    start = time.perf_counter()
    reply = get_chat_model().invoke("Reply with exactly one word: OK")
    print(f"chat     : {reply.content!r} ({time.perf_counter() - start:.1f}s)")
    print(f"embedding: {len(get_embeddings().embed_query('login test case'))} dimensions")
    print("\nAll checks passed.")
    return 0


def print_trace(run_id_prefix: str) -> int:
    run = repo.find_run(run_id_prefix)
    if run is None:
        print(f"No run found starting with '{run_id_prefix}'")
        return 1
    spans = repo.get_spans(run.id)
    print(f"run {run.id[:8]}  {run.kind}  {run.status}  {run.duration_ms or 0:.0f}ms"
          f"  config={run.config}")
    if run.error:
        print(f"  error: {run.error}")

    ids = {s.id for s in spans}
    children: dict[str | None, list] = {}
    for s in spans:
        parent = s.parent_id if s.parent_id in ids else None
        children.setdefault(parent, []).append(s)

    def walk(parent: str | None, depth: int) -> None:
        for s in sorted(children.get(parent, []), key=lambda x: x.started_at):
            tokens = f" tokens={s.tokens_in}->{s.tokens_out}" if s.tokens_in is not None else ""
            err = f"  ERROR: {s.error}" if s.error else ""
            print(f"{'  ' * (depth + 1)}- [{s.kind}] {s.name} {s.status} "
                  f"{s.duration_ms or 0:.0f}ms{tokens}{err}")
            walk(s.id, depth + 1)

    walk(None, 0)
    return 0


def demo() -> int:
    """One traced run: a fake tool call (with a secret to prove redaction) plus a real LLM call."""
    init_db()
    with start_run("demo", input={"question": "status code for not found?"}, tags=["demo"]) as run:
        with span("tool", "fake_lookup", input={"query": "http codes", "api_key": "sk-supersecretvalue1234567890"}) as sp:
            sp.set_output({"hits": 3})
        answer = get_chat_model().invoke(
            "Which HTTP status code means 'not found'? Answer in one sentence."
        )
        run.set_output({"answer": answer.content})
    print(f"Answer: {answer.content}\n")
    return print_trace(run.id)


def list_runs(limit: int) -> int:
    for r in repo.list_runs(limit):
        print(f"{r.id[:8]}  {r.kind:<12} {r.status:<10} {r.duration_ms or 0:>8.0f}ms  "
              f"{r.started_at:%Y-%m-%d %H:%M:%S}")
    return 0


def main() -> int:
    configure_logging()
    parser = argparse.ArgumentParser(prog="qa-platform")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    sub.add_parser("init-db")
    sub.add_parser("demo")
    runs = sub.add_parser("runs")
    runs.add_argument("--limit", type=int, default=20)
    trace = sub.add_parser("trace")
    trace.add_argument("run_id", help="full id or the first characters")
    args = parser.parse_args()

    try:
        if args.command == "doctor":
            return doctor()
        if args.command == "init-db":
            init_db()
            print(f"Tables ready in {get_settings().database_url}")
            return 0
        if args.command == "demo":
            return demo()
        if args.command == "runs":
            init_db()
            return list_runs(args.limit)
        if args.command == "trace":
            init_db()
            return print_trace(args.run_id)
    except QAPlatformError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

### Append to `Makefile`

```makefile
.PHONY: init-db demo runs

init-db:
	python -m qa_platform.cli init-db

demo:
	python -m qa_platform.cli demo

runs:
	python -m qa_platform.cli runs
```

---

## 6. Unit Tests & Verification

### `tests/conftest.py`

```python
import pytest

from qa_platform.core.settings import get_settings
from qa_platform.storage.db import init_db, reset_db_caches


@pytest.fixture
def db(tmp_path, monkeypatch):
    """A fresh empty SQLite database per test."""
    monkeypatch.setenv("QAP_DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("QAP_TRACING_ENABLED", "true")
    get_settings.cache_clear()
    reset_db_caches()
    init_db()
    yield
    reset_db_caches()
    get_settings.cache_clear()
```

### `tests/unit/test_redaction.py`

```python
import pytest

from qa_platform.core.redaction import sanitize

pytestmark = pytest.mark.unit


def test_sensitive_keys_are_masked_recursively():
    out = sanitize({"user": "a", "password": "p", "nested": {"Authorization": "Bearer abc", "ok": 1}})
    assert out["user"] == "a"
    assert out["password"] == "***"
    assert out["nested"]["Authorization"] == "***"
    assert out["nested"]["ok"] == 1


def test_secrets_inside_free_text_are_scrubbed():
    out = sanitize("call with sk-abcdefghijklmnopqrstuvwxyz and Bearer abc.def.ghi")
    assert "abcdefghijkl" not in out
    assert "abc.def.ghi" not in out


def test_long_text_is_truncated():
    out = sanitize("x" * 100, max_chars=10)
    assert out.startswith("x" * 10)
    assert "truncated 90 chars" in out


def test_unknown_objects_and_sets_become_json_safe_values():
    assert sorted(sanitize({1, 2})) == [1, 2]
    assert isinstance(sanitize(object()), str)
```

### `tests/unit/test_tracing.py`

```python
from uuid import uuid4

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from qa_platform.observability.langchain_handler import TraceHandler
from qa_platform.observability.tracer import span, start_run
from qa_platform.storage import repository as repo

pytestmark = pytest.mark.unit


def test_successful_run_is_recorded(db):
    with start_run("demo", input={"q": "hi"}, tags=["t"]) as run:
        run.set_output({"answer": "ok"})
    rec = repo.find_run(run.id)
    assert rec.status == "succeeded"
    assert rec.output == {"answer": "ok"}
    assert rec.duration_ms is not None
    assert "llm" in rec.config


def test_failed_run_records_error_and_reraises(db):
    with pytest.raises(ValueError, match="boom"):
        with start_run("demo") as run:
            raise ValueError("boom")
    rec = repo.find_run(run.id)
    assert rec.status == "failed"
    assert "ValueError: boom" in rec.error


def test_nested_spans_link_to_their_parent(db):
    with start_run("demo") as run:
        with span("node", "outer"):
            with span("tool", "inner"):
                pass
    by_name = {s.name: s for s in repo.get_spans(run.id)}
    assert by_name["outer"].parent_id is None
    assert by_name["inner"].parent_id == by_name["outer"].id


def test_failed_span_is_marked_failed(db):
    with pytest.raises(RuntimeError):
        with start_run("demo") as run:
            with span("tool", "flaky"):
                raise RuntimeError("tool crashed")
    spans = repo.get_spans(run.id)
    assert spans[0].status == "failed"
    assert "tool crashed" in spans[0].error


def test_span_outside_a_run_is_a_noop(db):
    with span("tool", "orphan") as sp:
        sp.set_output(1)
    assert repo.list_runs() == []


def test_storage_failure_never_breaks_the_app(db, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("db down")

    monkeypatch.setattr(repo, "create_run", boom)
    with start_run("demo"):
        result = 42
    assert result == 42


def test_secrets_are_redacted_before_storage(db):
    with start_run("demo", input={"password": "hunter2"}) as run:
        with span("tool", "t", input={"api_key": "abc"}):
            pass
    assert repo.find_run(run.id).input == {"password": "***"}
    assert repo.get_spans(run.id)[0].input == {"api_key": "***"}


def test_model_calls_are_traced_automatically(db):
    llm = FakeListChatModel(responses=["pong"], callbacks=[TraceHandler()])
    with start_run("demo") as run:
        assert llm.invoke("ping").content == "pong"
    spans = repo.get_spans(run.id)
    assert [s.kind for s in spans] == ["llm"]
    assert spans[0].status == "succeeded"
    assert spans[0].output["text"] == "pong"


def test_handler_records_tokens_model_and_tool_calls(db):
    handler = TraceHandler()
    rid = uuid4()
    message = AIMessage(
        content="",
        tool_calls=[{"name": "run_tests", "args": {"suite": "smoke"}, "id": "1"}],
        usage_metadata={"input_tokens": 3, "output_tokens": 5, "total_tokens": 8},
    )
    with start_run("demo") as run:
        handler.on_chat_model_start(
            {"name": "X"}, [[HumanMessage(content="run smoke")]],
            run_id=rid, metadata={"ls_model_name": "m1"},
        )
        handler.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]), run_id=rid)
    span_rec = repo.get_spans(run.id)[0]
    assert (span_rec.model, span_rec.tokens_in, span_rec.tokens_out) == ("m1", 3, 5)
    assert span_rec.output["tool_calls"] == [{"name": "run_tests", "args": {"suite": "smoke"}}]


def test_handler_marks_llm_errors(db):
    handler = TraceHandler()
    rid = uuid4()
    with start_run("demo") as run:
        handler.on_chat_model_start({"name": "X"}, [[HumanMessage(content="hi")]], run_id=rid)
        handler.on_llm_error(TimeoutError("slow"), run_id=rid)
    assert repo.get_spans(run.id)[0].status == "failed"


def test_feedback_needs_approval_before_use(db):
    with start_run("demo") as run:
        pass
    fid = repo.add_feedback(run.id, "correct", comment="wrong code", correction="use 404")
    assert [f.id for f in repo.list_feedback("pending")] == [fid]
    repo.review_feedback(fid, approve=True)
    assert [f.id for f in repo.list_feedback("approved")] == [fid]
    with pytest.raises(ValueError):
        repo.add_feedback(run.id, "maybe")


def test_eval_results_roundtrip_and_summary(db):
    eid = repo.create_eval_run("rag", "golden_v1", "1", "abc123", {"k": 4})
    repo.add_eval_results(eid, [
        {"case_id": "c1", "metric": "faithfulness", "score": 0.9, "threshold": 0.7, "passed": True},
        {"case_id": "c2", "metric": "faithfulness", "score": 0.5, "threshold": 0.7, "passed": False},
    ])
    repo.finish_eval_run(eid, "completed")
    summary = repo.eval_summary(eid)["faithfulness"]
    assert summary["avg_score"] == pytest.approx(0.7)
    assert summary["pass_rate"] == 0.5
```

---

## 7. Verification & Run Commands

```bash
pytest -m unit                          # Phase 1 + Phase 2 tests, no Ollama needed
ruff check src tests
make init-db
make demo                               # needs Ollama running
make runs
python -m qa_platform.cli trace <first 8 chars of a run id>
```

**Expected output for `make demo`:**

```text
Answer: The HTTP status code 404 means "Not Found".

run 3f9c1a2b  demo  succeeded  2431ms  config={'env': 'dev', 'llm': 'ollama/llama3.1:8b', ...}
  - [tool] fake_lookup succeeded 1ms
  - [llm] llama3.1:8b succeeded 2310ms tokens=31->14
```

Verify redaction on disk:

```bash
sqlite3 .data/qap.db "select input from spans where name='fake_lookup'"
# {"query": "http codes", "api_key": "***"}
```

Verify fail-open behavior:

```bash
QAP_DATABASE_URL=sqlite:////nonexistent/dir/x.db make demo
```

You'll see `trace_write_failed` warnings in the logs, and the answer still prints cleanly[cite: 3].

Save checkpoint commit:

```bash
git add . && git commit -m "Phase 2: storage layer and tracing"
```

---

## 8. Interview Talking Points for Phase 2

- **"How do you debug a bad LLM answer in production?"**  
  Every request has a run ID[cite: 3]. The span tree shows retrieved chunks, exact prompts, models, token counts, latency, and tool calls[cite: 3]. Without that, you're guessing[cite: 3].
- **"Why not just log it?"**  
  Logs are text for humans[cite: 3]. Traces are structured and queryable ("all runs where a tool failed this week" or "avg tokens per run")[cite: 3]. We keep structured logs and bind `run_id` to each line so logs and traces join together[cite: 3].
- **"How do you protect sensitive data in traces?"**  
  Redaction at storage boundaries (key/pattern based), payload size truncation, and tracing controls[cite: 3]. For strict compliance environments: field allowlists, retention policies, and encryption at rest[cite: 3].
- **"What happens when your observability backend is down?"**  
  Fail-open: DB calls are wrapped safely, errors are logged, and user execution continues[cite: 3]. Tracing should never trigger an outage[cite: 3].
- **"Why `contextvars`?"**  
  Tracks current run/span deep in async/thread tasks without passing context through every function parameter[cite: 3].
- **"How would you scale this?"**  
  Batch span writes to background worker queues, or export to OpenTelemetry/Langfuse[cite: 3]. Production scale can swap to Postgres by changing `QAP_DATABASE_URL` with zero application code changes[cite: 3].