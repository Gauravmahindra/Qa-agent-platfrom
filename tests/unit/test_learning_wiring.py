import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from tests.unit.agent_fakes import ScriptedChat, make_agent_registry

from qa_platform.agent.graph import AgentLimits, build_agent_graph
from qa_platform.agent.service import AgentService
from qa_platform.core.prompts import load_prompt
from qa_platform.knowledge.ingest import ingest
from qa_platform.knowledge.rag import NO_ANSWER, RagService
from qa_platform.knowledge.retriever import HybridRetriever
from qa_platform.storage import repository as repo

pytestmark = pytest.mark.unit


def test_examples_reach_skill_tasks_only_and_the_trace_keeps_the_original_task(db):
    registry, _ = make_agent_registry()
    model, limits = ScriptedChat(script=[AIMessage(content="ok")]), AgentLimits()
    graph = build_agent_graph(
        model,
        registry,
        limits=limits,
        checkpointer=MemorySaver(),
        system_prompt="x",
        skills={"generate_tests": "PLAYBOOK"},
    )
    service = AgentService(
        graph,
        limits,
        skills=("generate_tests",),
        examples=lambda skill, task: "<approved_examples>EX</approved_examples>",
    )
    first = service.run("write a test", skill="generate_tests")
    service.run("plain question")

    def human(call):
        return [m for m in model.seen[call] if m.type == "human"][-1].content

    assert "EX" in human(0) and "EX" not in human(1)
    assert repo.find_run(first.run_id).input["task"] == "write a test"


def test_rag_service_uses_the_configured_prompt(db, store, kb_dir, stub_llm):
    ingest(store, kb_dir, chunk_size=800, chunk_overlap=120)
    llm = stub_llm("A locked out user sees an error [1].")
    RagService(HybridRetriever(store, top_k=3), llm, prompt_name="rag_answer.v2").ask("locked out")
    assert llm.calls[0][0].content == load_prompt("rag_answer.v2")
    assert NO_ANSWER in " ".join(load_prompt("rag_answer.v2").split())


def test_eval_trend_shows_scores_over_time(db):
    for score in (0.5, 0.75):
        eid = repo.create_eval_run("rag", "d", "v1", "sha", {})
        repo.add_eval_results(
            eid,
            [
                {
                    "case_id": "c1",
                    "metric": "must_include",
                    "score": score,
                    "threshold": 1.0,
                    "passed": score >= 1.0,
                }
            ],
        )
    assert [round(t[2], 2) for t in repo.eval_trend("rag", "must_include")] == [0.5, 0.75]
