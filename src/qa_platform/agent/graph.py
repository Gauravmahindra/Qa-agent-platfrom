"""The QA agent as a LangGraph state machine we control.

    START -> model --(no tool calls)--------------------------> END
               |--(too many calls)--> limit ------------------> END
               |--(needs approval)--> approval --approved--> tools
               |                          '--rejected--> model
               '--(tools)-----------> tools --(budget left)--> model
                                              '--(no budget)--> limit

No "from __future__ import annotations": LangGraph reads node type hints at runtime.
"""

import json
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from qa_platform.agent.state import AgentState
from qa_platform.core.logging import get_logger
from qa_platform.core.prompts import load_prompt
from qa_platform.tools.base import ToolError, ToolResult
from qa_platform.tools.langchain_adapter import to_langchain_tools
from qa_platform.tools.registry import ToolRegistry

log = get_logger(__name__)
PROMPT_NAME = "qa_agent.v1"

MODEL_ERROR_TEXT = (
    "I could not get a response from the language model, so I stopped. "
    "No further actions were taken."
)
LIMIT_TEXT = {
    "max_steps": "I stopped before finishing because I reached the step limit. "
    "Tool results so far are in the conversation. Narrow the request or raise the limit.",
    "max_tool_calls": "I stopped before finishing because I reached the tool-call limit. "
    "Narrow the request or raise the limit.",
}


@dataclass(frozen=True)
class AgentLimits:
    max_steps: int = 8
    max_tool_calls: int = 12
    max_repeat: int = 2
    tool_output_chars: int = 4000
    approval_risks: frozenset[str] = frozenset({"write"})


def _failure_json(code: str, message: str, hint: str | None = None) -> str:
    return ToolResult.fail(ToolError(code, message, False, hint)).to_json()


def _signature(call: dict[str, Any]) -> str:
    return f"{call['name']}:{json.dumps(call['args'], sort_keys=True, default=str)}"


def _tool_message(call: dict[str, Any], content: str, ok: bool) -> ToolMessage:
    return ToolMessage(
        content=content,
        tool_call_id=call["id"],
        name=call["name"],
        status="success" if ok else "error",
    )


def build_agent_graph(
    llm: BaseChatModel,
    registry: ToolRegistry,
    *,
    allowed: set[str] | None = None,
    limits: AgentLimits = AgentLimits(),  # noqa: B008  (frozen dataclass, safe as default)
    checkpointer: BaseCheckpointSaver | None = None,
    system_prompt: str | None = None,
    skills: dict[str, str] | None = None,
):
    # LangChain is used ONLY to describe the tools to the model. Execution goes through
    # our registry, so validation, allowlists and error codes match the MCP server.
    model = llm.bind_tools(to_langchain_tools(registry, allowed))
    prompt = system_prompt or load_prompt(PROMPT_NAME)
    skill_texts = dict(skills or {})

    def system_text(state: AgentState) -> str:
        name = state.get("skill")
        if name and name in skill_texts:
            return f"{prompt}\n\n# Active skill: {name}\n{skill_texts[name]}"
        return prompt

    def requires_approval(tool_name: str) -> bool:
        # A tool outside the allowlist can never run, so never ask a human about it.
        # It goes straight to the tools node, which returns "unknown_tool" to the model.
        if allowed is not None and tool_name not in allowed:
            return False
        spec = registry.get(tool_name)
        return spec is not None and spec.risk.value in limits.approval_risks

    # ------------------------------------------------------------------ nodes
    def call_model(state: AgentState) -> dict[str, Any]:
        messages = [SystemMessage(content=system_text(state)), *state["messages"]]
        try:
            reply = model.invoke(messages)
        except Exception as exc:
            log.error("agent_model_error", error=f"{type(exc).__name__}: {exc}"[:300])
            return {"messages": [AIMessage(content=MODEL_ERROR_TEXT)], "stop_reason": "model_error"}
        return {"messages": [reply], "steps": state.get("steps", 0) + 1}

    def run_tools(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        seen = dict(state.get("seen") or {})
        made = state.get("tool_calls_made", 0)
        out: list[ToolMessage] = []
        for call in last.tool_calls:
            sig = _signature(call)
            seen[sig] = seen.get(sig, 0) + 1
            if seen[sig] > limits.max_repeat:
                text = _failure_json(
                    "repeated_call",
                    "You already made this exact call and got its result.",
                    "Change the arguments, use a different tool, or give your answer.",
                )
                out.append(_tool_message(call, text, ok=False))
                continue
            result = registry.call(call["name"], call["args"], allowed)
            made += 1
            out.append(_tool_message(call, result.to_json(limits.tool_output_chars), ok=result.ok))
        return {"messages": out, "tool_calls_made": made, "seen": seen}

    def approval(state: AgentState) -> dict[str, Any]:
        # On resume this node re-runs from the top, so nothing before interrupt() may
        # have side effects.
        last = state["messages"][-1]
        proposed = []
        for call in last.tool_calls:
            item: dict[str, Any] = {"tool": call["name"], "args": call["args"]}
            preview = registry.preview(call["name"], call["args"], allowed)
            spec = registry.get(call["name"])
            if preview:
                item["preview"] = preview
            elif spec is not None and spec.preview is not None:
                item["preview"] = "PREVIEW UNAVAILABLE. Do not approve a change you cannot see."
            proposed.append(item)
        decision = interrupt({"type": "approval_required", "calls": proposed})

        if isinstance(decision, dict):
            approved = bool(decision.get("approve"))
            reason = decision.get("reason") or "no reason given"
        else:
            approved, reason = bool(decision), "no reason given"
        if approved:
            return {"approved": True}
        text = _failure_json(
            "rejected_by_human",
            f"A human rejected this action: {reason}",
            "Do not retry it. Explain what you could not do, or propose an alternative.",
        )
        # every call needs an answer, or the next model request is malformed
        return {
            "approved": False,
            "messages": [_tool_message(c, text, ok=False) for c in last.tool_calls],
        }

    def limit(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        pending = (last.tool_calls or []) if isinstance(last, AIMessage) else []
        reason = "max_tool_calls" if pending else "max_steps"
        skipped = _failure_json("budget_exhausted", "Not executed: the tool budget is used up.")
        messages: list[Any] = [_tool_message(c, skipped, ok=False) for c in pending]
        messages.append(AIMessage(content=LIMIT_TEXT[reason]))
        return {"messages": messages, "stop_reason": reason}

    # ----------------------------------------------------------------- routing
    def after_model(state: AgentState) -> str:
        calls = getattr(state["messages"][-1], "tool_calls", None) or []
        if not calls:
            return END
        if state.get("tool_calls_made", 0) + len(calls) > limits.max_tool_calls:
            return "limit"
        if any(requires_approval(c["name"]) for c in calls):
            return "approval"
        return "tools"

    def after_tools(state: AgentState) -> str:
        return "limit" if state.get("steps", 0) >= limits.max_steps else "model"

    def after_approval(state: AgentState) -> str:
        return "tools" if state.get("approved") else "model"

    graph = StateGraph(AgentState)
    graph.add_node("model", call_model)
    graph.add_node("tools", run_tools)
    graph.add_node("approval", approval)
    graph.add_node("limit", limit)
    graph.add_edge(START, "model")
    graph.add_conditional_edges(
        "model", after_model, {"tools": "tools", "approval": "approval", "limit": "limit", END: END}
    )
    graph.add_conditional_edges("tools", after_tools, {"model": "model", "limit": "limit"})
    graph.add_conditional_edges("approval", after_approval, {"tools": "tools", "model": "model"})
    graph.add_edge("limit", END)
    return graph.compile(checkpointer=checkpointer)
