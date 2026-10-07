"""AgentService: runs the graph, handles pause/resume, returns a structured result."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from qa_platform.agent.graph import AgentLimits
from qa_platform.core.errors import AgentError
from qa_platform.core.logging import get_logger
from qa_platform.observability.tracer import start_run
from qa_platform.storage.models import new_id

log = get_logger(__name__)
WAITING_TEXT = "Waiting for your approval before continuing."


@dataclass
class AgentResult:
    run_id: str
    thread_id: str
    status: str  # completed | awaiting_approval | limit | error
    answer: str
    steps: int
    stop_reason: str | None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    pending_approval: dict[str, Any] | None = None

    def brief(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "steps": self.steps,
            "stop_reason": self.stop_reason,
            "tools": [t["tool"] for t in self.tool_calls],
            "failed_calls": [
                f"{t['tool']}:{t['error_code']}" for t in self.tool_calls if t["ok"] is False
            ],
            "answer": self.answer[:500],
        }


def _as_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
        ).strip()
    return str(content).strip()


def current_turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Messages since the last human message (a thread holds many turns)."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i:]
    return messages


def tool_trace(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """What the agent called, with what, and whether it worked. Phase 8 scores this."""
    replies = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    trace: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            ok, code = None, None
            reply = replies.get(call["id"])
            if reply is not None:
                try:
                    body = json.loads(_as_text(reply.content))
                    ok = body.get("ok")
                    code = (body.get("error") or {}).get("code")
                except ValueError:
                    pass
            trace.append({"tool": call["name"], "args": call["args"], "ok": ok, "error_code": code})
    return trace


class AgentService:
    """Runs the graph, handles pause/resume, returns a structured result."""

    def __init__(
        self,
        graph: Any,
        limits: AgentLimits,
        skills: tuple[str, ...] = (),
        examples: Callable[[str, str], str] | None = None,
    ) -> None:
        self.graph = graph
        self.limits = limits
        self.skills = tuple(skills)
        self.examples = examples
        self.recursion_limit = limits.max_steps * 3 + 6

    # ------------------------------------------------------------------ public
    def run(self, task: str, thread_id: str | None = None, skill: str | None = None) -> AgentResult:
        if skill is not None and skill not in self.skills:
            raise AgentError(f"Unknown skill '{skill}'. Available: {list(self.skills)}")
        thread_id = thread_id or new_id()
        if self._pending(self._config(thread_id)) is not None:
            raise AgentError("This thread is waiting for an approval. Resume it first.")
        content = task
        if skill and self.examples is not None:
            block = self.examples(skill, task)
            if block:
                content = f"{task}\n\n{block}"
        payload = {
            "messages": [HumanMessage(content=content)],
            "steps": 0,
            "tool_calls_made": 0,
            "seen": {},
            "approved": None,
            "stop_reason": None,
            "skill": skill,
        }
        return self._drive(payload, thread_id, task)  # the trace keeps the ORIGINAL task

    def resume(self, thread_id: str, approve: bool, reason: str | None = None) -> AgentResult:
        if self._pending(self._config(thread_id)) is None:
            raise AgentError(f"Thread '{thread_id}' has nothing waiting for approval.")
        command = Command(resume={"approve": approve, "reason": reason})
        return self._drive(command, thread_id, None)

    # ---------------------------------------------------------------- internals
    def _config(self, thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": self.recursion_limit}

    def _pending(self, config: dict[str, Any]) -> dict[str, Any] | None:
        snapshot = self.graph.get_state(config)
        for task in snapshot.tasks:
            for item in task.interrupts:
                return item.value
        return None

    def _drive(self, payload: Any, thread_id: str, task: str | None) -> AgentResult:
        config = self._config(thread_id)
        run_input = {"thread_id": thread_id, "task": task, "resumed": task is None}
        with start_run("agent_task", input=run_input, tags=["agent", f"thread:{thread_id}"]) as run:
            recursion_hit = False
            try:
                self.graph.invoke(payload, config)
            except GraphRecursionError:
                log.warning("agent_recursion_limit", thread_id=thread_id)
                recursion_hit = True
            result = self._result(run.id, thread_id, config, recursion_hit)
            run.set_output(result.brief())
        return result

    def _result(
        self, run_id: str, thread_id: str, config: dict[str, Any], recursion_hit: bool
    ) -> AgentResult:
        values = self.graph.get_state(config).values or {}
        turn = current_turn(values.get("messages", []))
        pending = self._pending(config)
        stop_reason = "recursion_limit" if recursion_hit else values.get("stop_reason")

        if pending is not None:
            status, answer = "awaiting_approval", WAITING_TEXT
        else:
            final = next(
                (m for m in reversed(turn) if isinstance(m, AIMessage) and not m.tool_calls), None
            )
            answer = _as_text(final.content) if final is not None else ""
            if stop_reason == "model_error":
                status = "error"
            elif stop_reason is not None:
                status = "limit"
            else:
                status = "completed"
        return AgentResult(
            run_id=run_id,
            thread_id=thread_id,
            status=status,
            answer=answer,
            steps=values.get("steps", 0),
            stop_reason=stop_reason,
            tool_calls=tool_trace(turn),
            pending_approval=pending,
        )
