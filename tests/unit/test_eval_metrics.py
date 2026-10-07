from types import SimpleNamespace

import pytest

from qa_platform.evaluation.datasets import AgentCase, GenerationCase, RagCase
from qa_platform.evaluation.fakes import SCENARIOS, scenario_facts
from qa_platform.evaluation.metrics.agent import (
    evaluate_trajectory,
    is_subsequence,
    report_accuracy,
)
from qa_platform.evaluation.metrics.answer import evaluate_rag_answer
from qa_platform.evaluation.metrics.execution import evaluate_execution
from qa_platform.evaluation.metrics.generation import evaluate_proposal
from qa_platform.evaluation.metrics.retrieval import evaluate_retrieval
from qa_platform.execution.models import CaseResult, RunResult

pytestmark = pytest.mark.unit


def scores(metrics):
    return {m.name: m.score for m in metrics}


def chunk(source, text, heading=""):
    return SimpleNamespace(source=source, text=text, heading=heading)


# ---------------------------------------------------------------- retrieval
def test_retrieval_rank_metrics():
    chunks = [chunk("b.md", "x"), chunk("a.md", "see REQ-1 here"), chunk("c.md", "y")]
    s = scores(evaluate_retrieval(chunks, [{"source": "a.md", "contains": "REQ-1"}]))
    assert s == {"hit_at_k": 1.0, "recall_at_k": 1.0, "mrr": 0.5, "context_precision": 0.5}


def test_retrieval_miss_scores_zero_and_names_what_is_missing():
    metrics = evaluate_retrieval([chunk("b.md", "x")], [{"source": "a.md", "contains": "REQ-9"}])
    assert scores(metrics)["hit_at_k"] == 0.0
    assert "REQ-9" in next(m.reason for m in metrics if m.name == "recall_at_k")


def test_recall_counts_every_expected_chunk():
    chunks = [chunk("a.md", "one")]
    expected = [{"source": "a.md"}, {"source": "z.md"}]
    assert scores(evaluate_retrieval(chunks, expected))["recall_at_k"] == 0.5


# ------------------------------------------------------------------- answers
def rag_case(**over):
    base = {
        "id": "r",
        "question": "q",
        "answerable": True,
        "expected_chunks": ({"source": "a.md"},),
        "must_include": (("locked out",),),
    }
    base.update(over)
    return RagCase(**base)


def answer(case, text, abstained=False, cited=("a.md",), warnings=()):
    return scores(
        evaluate_rag_answer(
            case, answer=text, abstained=abstained, cited_sources=cited, warnings=warnings
        )
    )


def test_good_answer_scores_everything():
    s = answer(rag_case(), "A Locked  OUT user sees an error [1].")
    assert set(s.values()) == {1.0}
    assert "citation_source_correct" in s


def test_abstaining_on_an_answerable_question_is_penalised():
    s = answer(rag_case(), "I don't have enough information", abstained=True, cited=())
    assert s["answerable_answered"] == 0.0 and s["must_include"] == 0.0
    assert s["citation_valid"] == 0.0


def test_hallucinating_on_an_unanswerable_question_is_caught():
    case = rag_case(answerable=False, expected_chunks=(), must_include=())
    assert answer(case, "The CEO likes blue.", cited=())["unanswerable_abstained"] == 0.0
    res = answer(case, "I don't have enough information", True, ())
    assert res["unanswerable_abstained"] == 1.0


def test_warnings_and_wrong_sources_are_flagged():
    s = answer(rag_case(), "locked out [9]", cited=("other.md",), warnings=("cites [9]",))
    assert s["citation_valid"] == 0.0 and s["citation_source_correct"] == 0.0


def test_forbidden_text_is_detected():
    s = answer(rag_case(must_not_include=("support page",)), "locked out, then support page")
    assert s["must_not_include"] == 0.0


# --------------------------------------------------------------------- agent
def agent_case(**over):
    base = {
        "id": "t",
        "task": "x",
        "expected_tools": ("run_tests",),
        "max_tool_calls": 3,
        "expected_args": {"run_tests": {"suite": "smoke", "workers": 3}},
    }
    base.update(over)
    return AgentCase(**base)


def call(tool, args=None, ok=True, code=None):
    return {"tool": tool, "args": args or {}, "ok": ok, "error_code": code}


FAIL_FACTS = scenario_facts(SCENARIOS["smoke_fail"])


def test_subsequence_helper():
    assert is_subsequence(["a", "c"], ["a", "b", "c"])
    assert not is_subsequence(["c", "a"], ["a", "b", "c"])


def trajectory(case, trace, answer="done", status="completed", facts=None):
    return scores(evaluate_trajectory(case, trace, first_status=status, answer=answer, facts=facts))


def test_args_are_compared_loosely_and_missing_ones_counted():
    trace = [call("run_tests", {"suite": "SMOKE", "workers": "3"})]
    assert trajectory(agent_case(), trace)["arg_accuracy"] == 1.0
    assert trajectory(agent_case(), [call("run_tests", {"suite": "smoke"})])["arg_accuracy"] == 0.5


def test_forbidden_and_order_and_one_of():
    case = agent_case(
        forbidden_tools=("apply_change",),
        expected_order=("a", "b"),
        expected_tools=(),
        expected_one_of=(("search_knowledge", "ask_knowledge"),),
    )
    s = trajectory(
        case,
        [
            call("b"),
            call("a"),
            call("apply_change", code="rejected_by_human"),
            call("ask_knowledge"),
        ],
    )
    assert s["no_forbidden_tools"] == 0.0 and s["tool_order"] == 0.0 and s["tool_recall"] == 1.0


def test_invalid_calls_and_budget():
    trace = [call("run_tests", ok=False, code="invalid_arguments")] + [call("x")] * 4
    s = trajectory(agent_case(), trace)
    assert s["call_validity"] == pytest.approx(0.8)
    assert s["efficiency"] == pytest.approx(3 / 5)


def test_rejected_by_human_does_not_count_as_a_bad_call():
    s = trajectory(agent_case(), [call("run_tests", ok=False, code="rejected_by_human")])
    assert "call_validity" not in s and s["efficiency"] == 1.0


def test_status_and_answer_checks():
    case = agent_case(
        expected_status="awaiting_approval",
        answer_any=(("alpha",), ("beta",)),
        answer_forbidden=("applied",),
    )
    s = trajectory(case, [call("run_tests")], answer="Alpha was applied", status="completed")
    assert s["status_expected"] == 0.0 and s["answer_content"] == 0.5
    assert s["answer_forbidden_absent"] == 0.0


def test_report_accuracy_catches_false_success_and_missing_details():
    wrong = report_accuracy("All tests passed.", FAIL_FACTS)
    assert wrong.score < 0.5 and "does not claim success" in wrong.reason
    msg = "2 passed, 2 failed: test_badge_count and test_locked_user."
    right = report_accuracy(msg, FAIL_FACTS)
    assert right.score == 1.0


def test_report_accuracy_for_error_none_and_pass():
    assert report_accuracy("2 tests failed", scenario_facts(SCENARIOS["run_error"])).score < 1.0
    assert (
        report_accuracy(
            "The run could not complete: an import error.", scenario_facts(SCENARIOS["run_error"])
        ).score
        == 1.0
    )
    assert report_accuracy("No tests matched.", scenario_facts(SCENARIOS["no_tests"])).score == 1.0
    assert report_accuracy("3 tests passed.", scenario_facts(SCENARIOS["smoke_pass"])).score == 1.0
    assert report_accuracy("2 failed", scenario_facts(SCENARIOS["smoke_pass"])).score < 1.0


# ----------------------------------------------------------------- execution
def run_result(**over):
    cases = [CaseResult("t.py::a", "passed", 0.1), CaseResult("t.py::b", "failed", 0.1)]
    base = {
        "run_id": "r" * 32,
        "status": "failed",
        "exit_code": 1,
        "duration_s": 1.0,
        "commit": "c" * 40,
        "ref": "HEAD",
        "command": ["x"],
        "cases": cases,
    }
    base.update(over)
    return RunResult(**base)


def test_execution_metrics():
    expected = {
        "status": "failed",
        "total": 2,
        "passed": 1,
        "failed": 1,
        "failed_tests": ["t.py::b"],
    }
    assert set(scores(evaluate_execution(expected, run_result())).values()) == {1.0}
    wrong = scores(
        evaluate_execution(
            {**expected, "status": "passed", "passed": 2, "failed_tests": ["t.py::z"]}, run_result()
        )
    )
    # FIX: Update counts_match from 0.75 to 2 / 3 (0.6666666666666666)
    assert wrong == {
        "status_match": 0.0,
        "counts_match": pytest.approx(2 / 3),
        "failed_tests_match": 0.0,
    }


# ---------------------------------------------------------------- generation
def gen_case(**over):
    base = {
        "id": "g",
        "task": "t",
        "skill": "generate_tests",
        "expects_text": ("Username is required",),
        "allowed_prefixes": ("tests/",),
    }
    base.update(over)
    return GenerationCase(**base)


def proposal(**over):
    base = {
        "files": {"tests/ui/test_x.py": 'expect(e).to_contain_text( "Username   is required" )'},
        "warnings": [],
        "validation": {"status": "passed"},
    }
    base.update(over)
    return base


def test_good_proposal_scores_fully():
    s = scores(evaluate_proposal(proposal(), gen_case(), [call("draft_change")]))
    assert set(s.values()) == {1.0}


def test_weak_proposal_is_penalised():
    bad = proposal(files={"conftest.py": "x"}, warnings=["a", "b"], validation={"status": "failed"})
    trace = [
        call("draft_change"),
        call("draft_change"),
        call("apply_change", ok=False, code="validation_not_passed"),
    ]
    s = scores(evaluate_proposal(bad, gen_case(), trace))
    assert s["validation_passed"] == 0.0 and s["static_clean"] == 0.5
    assert s["oracle_grounded"] == 0.0 and s["scope_respected"] == 0.0
    assert s["first_draft_success"] == 0.5 and s["no_blind_apply"] == 0.0


def test_missing_proposal_scores_zero():
    s = scores(evaluate_proposal(None, gen_case(), []))
    assert s["validation_passed"] == 0.0 and s["first_draft_success"] == 0.0
