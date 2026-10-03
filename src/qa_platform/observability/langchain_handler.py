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
    raise_error = False  # a tracing bug must never crash the model call

    def __init__(self) -> None:
        self._open: dict[str, float] = {}

    # ---- helpers ----------------------------------------------------------
    def _begin(
        self, run_id: UUID, kind: str, name: str, payload: Any, model: str | None = None
    ) -> None:
        qa_run = current_run_id()
        sid = str(run_id)
        if qa_run is None or sid in self._open:  # no active run, or duplicate callback
            return
        self._open[sid] = time.perf_counter()
        safe_call(repo.start_span, sid, qa_run, current_span_id(), kind, name, payload, model)

    def _finish(
        self,
        run_id: UUID,
        status: str,
        output: Any = None,
        error: str | None = None,
        tokens_in: int | None = None,
        tokens_out: int | None = None,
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
        self,
        serialized: dict[str, Any] | None,
        messages: list[list[Any]],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        model = (metadata or {}).get("ls_model_name") or (serialized or {}).get("name")
        payload = {"messages": [{"role": m.type, "content": m.content} for m in messages[0]]}
        self._begin(run_id, "llm", model or "chat_model", payload, model)

    def on_llm_start(
        self,
        serialized: dict[str, Any] | None,
        prompts: list[str],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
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
        name = (serialized or {}).get("name") or "retriever"
        self._begin(run_id, "retrieval", name, {"query": query})

    def on_retriever_end(self, documents: list[Any], *, run_id: UUID, **kwargs: Any) -> None:
        docs = [
            {"source": d.metadata.get("source"), "preview": d.page_content[:200]} for d in documents
        ]
        self._finish(run_id, "succeeded", {"documents": docs})

    def on_retriever_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._finish(run_id, "failed", error=f"{type(error).__name__}: {error}")


@lru_cache(maxsize=1)
def get_trace_handler() -> TraceHandler:
    return TraceHandler()
