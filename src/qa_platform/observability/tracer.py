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
        # every log line inside the run gets run_id attached
        with structlog.contextvars.bound_contextvars(run_id=active.id):
            yield active
    except Exception as exc:
        status, error = "failed", f"{type(exc).__name__}: {exc}"
        raise
    except BaseException:  # Ctrl+C, task cancelled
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
    if run_id is None:  # no active run: do nothing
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
            repo.finish_span,
            active.id,
            status,
            active._output,
            error,
            duration,
            active._tokens_in,
            active._tokens_out,
            active._model,
        )
        _span_id_var.reset(token)
