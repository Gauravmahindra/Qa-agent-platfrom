# No "from __future__ import annotations" here on purpose: LangGraph reads these type
# hints at runtime.
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]  # appended, never overwritten
    steps: int  # model calls in this task
    tool_calls_made: int  # tools actually executed in this task
    seen: dict[str, int]  # signature of each call -> times requested (loop guard)
    approved: bool | None  # outcome of the last approval step
    stop_reason: str | None  # max_steps | max_tool_calls | model_error | None
    skill: str | None
