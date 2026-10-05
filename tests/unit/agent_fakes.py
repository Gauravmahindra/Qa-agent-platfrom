from itertools import count
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from qa_platform.tools.base import Risk, ToolArgs, ToolSpec
from qa_platform.tools.registry import ToolRegistry

_ids = count(1)


def tool_msg(*calls: tuple[str, dict]) -> AIMessage:
    """An AI reply that requests one or more tool calls (unique ids)."""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": n, "args": a, "id": f"call_{next(_ids)}", "type": "tool_call"}
            for n, a in calls
        ],
    )


class ScriptedChat(BaseChatModel):
    """Replays prepared replies. When the script runs out, the last reply repeats."""

    script: list[Any]
    seen: list[Any] = Field(default_factory=list)
    position: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        reply = self.script[min(self.position, len(self.script) - 1)]
        self.position += 1
        # id=None: LangGraph assigns ids, and a reused id would REPLACE an older message
        return ChatResult(
            generations=[ChatGeneration(message=reply.model_copy(update={"id": None}))]
        )


class BrokenChat(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "broken"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise ConnectionError("model server is down")


class EchoArgs(ToolArgs):
    text: str = Field(min_length=1)


class DeployArgs(ToolArgs):
    target: str = Field(min_length=1)


def make_agent_registry() -> tuple[ToolRegistry, dict[str, int]]:
    calls = {"echo": 0, "deploy": 0}

    def echo(a):
        calls["echo"] += 1
        return {"echo": a.text}

    def deploy(a):
        calls["deploy"] += 1
        return {"deployed": a.target}

    reg = ToolRegistry()
    reg.register(ToolSpec("echo", "Echo text.", EchoArgs, echo, Risk.READ))
    reg.register(
        ToolSpec(
            "deploy",
            "Deploy something.",
            DeployArgs,
            deploy,
            Risk.WRITE,
            preview=lambda a: f"Would deploy {a.target}",
        )
    )
    return reg, calls
