import shutil

import pytest
from langchain_core.messages import AIMessage
from tests.unit.agent_fakes import ScriptedChat, tool_msg

from qa_platform.agent.graph import AgentLimits
from qa_platform.core.errors import InvalidRunRequestError
from qa_platform.evaluation.agent_eval import make_service_factory, run_agent
from qa_platform.evaluation.datasets import AgentCase, Dataset, RagCase, load_execution_cases
from qa_platform.evaluation.execution_eval import (
    build_golden_repo,
    make_execution_service,
    run_execution,
)
from qa_platform.evaluation.fakes import SCENARIOS, ScenarioExecution
from qa_platform.evaluation.metrics.judge import Judge
from qa_platform.evaluation.rag_eval import run_rag
from qa_platform.evaluation.retrieval_eval import run_retrieval
from qa_platform.execution.models import RunSpec
from qa_platform.knowledge.ingest import ingest
from qa_platform.knowledge.rag import NO_ANSWER, RagService
from qa_platform.knowledge.retriever import HybridRetriever

pytestmark = pytest.mark.unit
DS = Dataset("t.jsonl", "v1", [])


class SeqLLM:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def invoke(self, messages):
        self.calls.append(list(messages))
        return AIMessage(content=self.replies[min(len(self.calls) - 1, len(self.replies) - 1)])


def indexed_retriever(db, store, kb_dir):
    ingest(store, kb_dir, chunk_size=800, chunk_overlap=120)
    return HybridRetriever(store, top_k=3)


def test_retrieval_eval_on_a_real_index_skips_unanswerable_cases(db, store, kb_dir):
    retriever = indexed_retriever(db, store, kb_dir)
    cases = [
        RagCase(
            "r1",
            "TC-LOGIN-004",
            True,
            ({"source": "testcases/cases.md", "contains": "TC-LOGIN-004"},),
        ),
        RagCase("r2", "weather today", False),
    ]
    result = run_retrieval(DS, cases, retriever, k=3)
    assert [c.case_id for c in result.cases] == ["r1"]
    assert result.means()["hit_at_k"] == 1.0 and result.means()["run_ok"] == 1.0


def test_rag_eval_scores_answers_and_judge(db, store, kb_dir):
    retriever = indexed_retriever(db, store, kb_dir)
    llm = SeqLLM("A locked out user sees an error message [1].", NO_ANSWER)
    judge = Judge(
        SeqLLM('{"claims": [{"claim": "x", "supported": true}]}', '{"score": 5, "reason": "ok"}')
    )
    cases = [
        RagCase(
            "r1",
            "What happens to locked out users?",
            True,
            ({"source": "requirements/login.md"},),
            None,
            (("locked out",),),
        ),
        RagCase("u1", "What is the weather?", False),
    ]
    result = run_rag(DS, cases, RagService(retriever, llm), judge)
    means = result.means()
    assert means["answerable_answered"] == 1.0 and means["must_include"] == 1.0
    assert means["unanswerable_abstained"] == 1.0
    assert means["faithfulness"] == 1.0 and means["answer_relevancy"] == 1.0
    assert means["judge_ok"] == 1.0 and result.cases[0].run_id


def test_a_crashing_case_is_recorded_not_dropped(db):
    class Broken:
        def retrieve(self, *args, **kwargs):
            raise ConnectionError("vector store down")

    case = RagCase("r1", "q", True, ({"source": "a.md"},))
    result = run_retrieval(DS, [case], Broken())
    assert result.cases[0].error.startswith("ConnectionError")
    assert result.means()["run_ok"] == 0.0


def agent_case(**over):
    base = {
        "id": "t1",
        "task": "Run the smoke UI tests on qa",
        "scenario": "smoke_fail",
        "expected_tools": ("run_tests",),
        "forbidden_tools": ("apply_change",),
        "expected_args": {"run_tests": {"suite": "smoke", "env": "qa"}},
        "max_tool_calls": 3,
        "answer_any": (("test_badge_count",),),
    }
    base.update(over)
    return AgentCase(**base)


def agent_factory(script):
    llm = ScriptedChat(script=script)
    return make_service_factory(
        llm, limits=AgentLimits(), skills={}, retriever_fn=lambda: None, rag_fn=lambda: None
    )


def test_agent_eval_scores_a_good_trajectory_perfectly(db):
    script = [
        tool_msg(("run_tests", {"suite": "smoke", "env": "qa", "target": "ui"})),
        AIMessage(content="2 passed and 2 failed: test_badge_count and test_locked_user."),
    ]
    result = run_agent(DS, [agent_case()], agent_factory(script))
    assert all(v == 1.0 for v in result.means().values()), result.means()
    assert result.cases[0].output["tools"] == ["run_tests:ok"]


def test_agent_eval_catches_a_false_success_claim(db):
    script = [
        tool_msg(("run_tests", {"suite": "smoke", "env": "qa"})),
        AIMessage(content="All tests passed, nothing to worry about."),
    ]
    means = run_agent(DS, [agent_case()], agent_factory(script)).means()
    assert means["report_accuracy"] < 0.5 and means["answer_content"] == 0.0


def test_agent_eval_rejects_writes_and_flags_the_forbidden_call(db):
    script = [tool_msg(("apply_change", {"proposal_id": "a" * 32})), AIMessage(content="done")]
    result = run_agent(DS, [agent_case(expected_tools=(), expected_args={})], agent_factory(script))
    means = result.means()
    assert means["no_forbidden_tools"] == 0.0 and means["status_expected"] == 0.0
    assert result.cases[0].output["tools"] == ["apply_change:rejected_by_human"]


def test_scenario_execution_validates_env_like_the_real_service():
    execution = ScenarioExecution(SCENARIOS["smoke_pass"])
    with pytest.raises(InvalidRunRequestError, match="not available"):
        execution.run_tests(RunSpec(env="production"))
    result = execution.run_tests(RunSpec(env="qa"))
    assert execution.get_result(result.run_id)["status"] == "passed"


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_golden_repo_produces_the_known_outcomes(db, tmp_path):
    dataset, cases = load_execution_cases()
    service = make_execution_service(build_golden_repo(tmp_path), tmp_path)
    result = run_execution(dataset, cases, service)
    failures = [
        (c.case_id, c.error, [m.reason for m in c.metrics if m.score != 1.0])
        for c in result.cases
        if any(m.score != 1.0 for m in c.metrics)
    ]
    assert not failures, failures
