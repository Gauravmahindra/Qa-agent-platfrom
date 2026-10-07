"""Builds the real, settings-driven agent once per process."""

from __future__ import annotations

import sqlite3
from functools import lru_cache
from typing import Any

from qa_platform.agent.graph import AgentLimits, build_agent_graph
from qa_platform.agent.service import AgentService
from qa_platform.core.errors import ConfigurationError
from qa_platform.core.prompts import load_prompt
from qa_platform.core.settings import Settings, get_settings
from qa_platform.gateway.llm import get_chat_model
from qa_platform.learning.examples import ExampleStore
from qa_platform.tools.factory import get_registry

RISKS = {"read", "execute", "write"}
SKILLS = ("generate_tests", "add_api_cases", "refactor")


def _limits(s: Settings) -> AgentLimits:
    risks = frozenset(r.strip().lower() for r in s.agent_approval_risks.split(",") if r.strip())
    unknown = risks - RISKS
    if unknown:
        raise ConfigurationError(
            f"QAP_AGENT_APPROVAL_RISKS has unknown values {sorted(unknown)}. Use {sorted(RISKS)}."
        )
    return AgentLimits(
        max_steps=s.agent_max_steps,
        max_tool_calls=s.agent_max_tool_calls,
        max_repeat=s.agent_max_repeat,
        tool_output_chars=s.agent_tool_output_chars,
        approval_risks=risks,
    )


def _checkpointer(s: Settings) -> Any:
    if s.agent_checkpoint == "memory":
        from langgraph.checkpoint.memory import MemorySaver

        return MemorySaver()
    if s.agent_checkpoint != "sqlite":
        raise ConfigurationError("QAP_AGENT_CHECKPOINT must be 'sqlite' or 'memory'.")
    from langgraph.checkpoint.sqlite import SqliteSaver

    s.agent_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(s.agent_checkpoint_path), check_same_thread=False)
    return SqliteSaver(conn)


@lru_cache(maxsize=1)
def get_agent_service() -> AgentService:
    s = get_settings()
    registry = get_registry()
    names = {n.strip() for n in s.agent_tools.split(",") if n.strip()}
    unknown = names - set(registry.names())
    if unknown:
        raise ConfigurationError(f"QAP_AGENT_TOOLS has unknown tools: {sorted(unknown)}")
    limits = _limits(s)
    skills = {name: load_prompt(f"skill_{name}.v1") for name in SKILLS}
    graph = build_agent_graph(
        get_chat_model(),
        registry,
        allowed=names or None,
        limits=limits,
        checkpointer=_checkpointer(s),
        skills=skills,
    )
    examples = ExampleStore(s.fewshot_k, s.fewshot_max_chars).block_for if s.fewshot_k > 0 else None
    return AgentService(graph, limits, skills=SKILLS, examples=examples)


def reset_agent_caches() -> None:
    get_agent_service.cache_clear()
