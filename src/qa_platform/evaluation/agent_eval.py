"""Runs the real agent graph with the real model against scenario tools."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from qa_platform.agent import graph as agent_graph
from qa_platform.agent.graph import AgentLimits, build_agent_graph
from qa_platform.agent.service import AgentService
from qa_platform.core.prompts import load_prompt
from qa_platform.core.settings import get_settings
from qa_platform.evaluation.common import clip, run_cases
from qa_platform.evaluation.datasets import AgentCase, Dataset
from qa_platform.evaluation.fakes import (
    ScenarioExecution,
    StubChanges,
    get_scenario,
    scenario_facts,
)
from qa_platform.evaluation.metrics.agent import evaluate_trajectory
from qa_platform.evaluation.models import CaseResult, SuiteResult
from qa_platform.knowledge.factory import get_rag_service, get_retriever
from qa_platform.tools.qa_tools import Services, build_registry

MAX_APPROVAL_ROUNDS = 3


def make_service_factory(
    llm: Any,
    *,
    limits: AgentLimits | None = None,
    skills: dict[str, str] | None = None,
    retriever_fn: Callable[[], Any] | None = None,
    rag_fn: Callable[[], Any] | None = None,
) -> Callable[[AgentCase], AgentService]:
    settings = get_settings()
    if limits is None:
        from qa_platform.agent.factory import _limits

        limits = _limits(settings)
    if skills is None:
        from qa_platform.agent.factory import SKILLS

        skills = {name: load_prompt(f"skill_{name}.v1") for name in SKILLS}
    retriever_fn = retriever_fn or get_retriever
    rag_fn = rag_fn or get_rag_service

    def make(case: AgentCase) -> AgentService:
        scenario = get_scenario(case.scenario)
        execution, changes = ScenarioExecution(scenario), StubChanges(scenario)
        services = Services(
            execution=lambda: execution, retriever=retriever_fn, rag=rag_fn, changes=lambda: changes
        )
        registry = build_registry(services, settings.tool_output_max_chars)
        graph = build_agent_graph(
            llm, registry, limits=limits, checkpointer=MemorySaver(), skills=skills
        )
        return AgentService(graph, limits, skills=tuple(skills))

    return make


def run_agent(
    dataset: Dataset, cases: list[AgentCase], make_service: Callable[[AgentCase], AgentService]
) -> SuiteResult:
    def one(case: AgentCase) -> CaseResult:
        service = make_service(case)
        result = service.run(case.task, skill=case.skill)
        first_status = result.status
        for _ in range(MAX_APPROVAL_ROUNDS):  # evaluation NEVER approves a write
            if result.status != "awaiting_approval":
                break
            result = service.resume(
                result.thread_id, approve=False, reason="evaluation harness never approves"
            )
        metrics = evaluate_trajectory(
            case,
            result.tool_calls,
            first_status=first_status,
            answer=result.answer,
            facts=scenario_facts(get_scenario(case.scenario)),
        )
        output = {
            "first_status": first_status,
            "final_status": result.status,
            "steps": result.steps,
            "tools": [
                f"{t['tool']}:{'ok' if t['ok'] else t['error_code']}" for t in result.tool_calls
            ],
            "answer": clip(result.answer),
        }
        return CaseResult(case.id, metrics, output, run_id=result.run_id)

    config = {"agent_prompt": getattr(agent_graph, "PROMPT_NAME", "?")}
    return run_cases("agent", dataset, cases, one, config)
