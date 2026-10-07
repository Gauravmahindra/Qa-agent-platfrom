import pytest
from tests.unit.learning_helpers import make_retriever

from qa_platform.core.errors import LearningError
from qa_platform.evaluation.datasets import Dataset, RagCase
from qa_platform.evaluation.feedback_eval import run_feedback
from qa_platform.knowledge.rag import NO_ANSWER, RagService
from qa_platform.learning.check import Stack, compare

pytestmark = pytest.mark.unit

DOC_A = {"requirements/a.md": "# Rules\n\n## Alpha rule\nalpha bravo charlie delta echo\n"}
LEARNED = {
    "learned/fb_1.md": "# Verified answers\n\n## LEARNED-abc123 zulu quebec\n"
    "Question: zulu quebec\nVerified answer: papa romeo\n"
}
DISTRACTOR = {
    "learned/x.md": ("# V\n\n## LEARNED-1 alpha bravo charlie\n" + "alpha bravo charlie " * 10)
}
GOLDEN = [
    RagCase(
        "g1",
        "alpha bravo charlie",
        True,
        ({"source": "requirements/a.md", "contains": "Alpha rule"},),
    )
]
STAGED = RagCase(
    "fb_abc", "zulu quebec", True, ({"source": "learned/fb_1.md", "contains": "LEARNED-abc123"},)
)


def stacks(db, tmp_path, extra):
    return (
        Stack(make_retriever(DOC_A, tmp_path, "ctl")),
        Stack(make_retriever({**DOC_A, **extra}, tmp_path, "cand")),
    )


def test_a_good_lesson_passes_and_the_gain_is_visible(db, tmp_path):
    ctl, cand = stacks(db, tmp_path, LEARNED)
    report = compare(ctl, cand, golden=GOLDEN, existing=[], staged=[STAGED], with_rag=False)
    pair = report.suites["feedback_staged_retrieval"]
    assert report.passed, report.failures
    assert pair["control"]["hit_at_k"] == 0.0 and pair["candidate"]["hit_at_k"] == 1.0
    assert "feedback_staged_retrieval.hit_at_k" in report.improved()


def test_a_lesson_that_displaces_a_good_answer_is_blocked(db, tmp_path):
    ctl, cand = stacks(db, tmp_path, DISTRACTOR)
    report = compare(ctl, cand, golden=GOLDEN, existing=[], staged=[], with_rag=False)
    assert not report.passed
    assert any("golden retrieval: mrr fell" in f for f in report.failures)


def test_staged_knowledge_that_cannot_be_retrieved_is_blocked(db, tmp_path):
    ctl, cand = stacks(db, tmp_path, LEARNED)
    wrong = RagCase("fb_x", "zulu quebec", True, ({"source": "learned/missing.md"},))
    report = compare(ctl, cand, golden=[], existing=[], staged=[wrong], with_rag=False)
    assert not report.passed and "fb_x: hit_at_k=0.00" in report.failures[0]


def rag_stacks(db, tmp_path, stub_llm, control_reply, candidate_reply):
    ctl_ret = make_retriever(DOC_A, tmp_path, "ctl")
    cand_ret = make_retriever(DOC_A, tmp_path, "cand")
    return (
        Stack(ctl_ret, RagService(ctl_ret, stub_llm(control_reply))),
        Stack(cand_ret, RagService(cand_ret, stub_llm(candidate_reply))),
    )


def test_an_abstain_lesson_needs_the_candidate_to_refuse(db, tmp_path, stub_llm):
    row = RagCase("fb_u", "weather in paris", False)
    ctl, cand = rag_stacks(db, tmp_path, stub_llm, "It is sunny [1].", NO_ANSWER)
    good = compare(ctl, cand, golden=[], existing=[], staged=[row], with_rag=True)
    pair = good.suites["feedback_staged_rag"]
    assert good.passed and pair["control"]["unanswerable_abstained"] == 0.0
    assert pair["candidate"]["unanswerable_abstained"] == 1.0

    ctl, cand = rag_stacks(db, tmp_path, stub_llm, NO_ANSWER, "It is sunny [1].")
    bad = compare(ctl, cand, golden=[], existing=[], staged=[row], with_rag=True)
    assert not bad.passed and "unanswerable_abstained" in bad.failures[0]


def test_with_rag_needs_a_rag_service_on_both_sides(db, tmp_path):
    ctl, cand = stacks(db, tmp_path, {})
    with pytest.raises(LearningError, match="RAG service"):
        compare(ctl, cand, golden=[], existing=[], staged=[], with_rag=True)


def test_feedback_suite_scores_retrieval_and_answers(db, tmp_path, stub_llm):
    retriever = make_retriever({**DOC_A, **LEARNED}, tmp_path, "live")
    service = RagService(retriever, stub_llm("Papa romeo [1]."))
    result = run_feedback(Dataset("f.jsonl", "v", []), [STAGED], retriever, service)
    means = result.means()
    assert means["hit_at_k"] == 1.0 and means["answerable_answered"] == 1.0
