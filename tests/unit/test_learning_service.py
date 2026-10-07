import json

import pytest

from qa_platform.core.errors import LearningError
from qa_platform.evaluation.datasets import parse_rag
from qa_platform.learning.examples import ExampleStore
from qa_platform.learning.service import LearningService
from qa_platform.observability.tracer import span, start_run
from qa_platform.storage import repository as repo

pytestmark = pytest.mark.unit
PID = "a" * 32
TEST_CODE = "import pytest\n\n\n@pytest.mark.smoke\ndef test_x():\n    assert True\n"


@pytest.fixture
def env(db, tmp_path):
    calls: list[int] = []
    (tmp_path / "kb").mkdir()
    svc = LearningService(
        knowledge_dir=tmp_path / "kb",
        regression_file=tmp_path / "fb.jsonl",
        proposals_dir=tmp_path / "proposals",
        reingest=lambda: calls.append(1),
        skills=("generate_tests", "add_api_cases"),
    )
    return svc, calls, tmp_path


def rag_feedback(rating="correct", correction="Tax is 8 percent of the item total.", approve=True):
    with start_run("rag_query", input={"question": "How is tax calculated?"}) as run:
        run.set_output(
            {"answer": "10 percent [1]", "abstained": False, "warnings": [], "sources": ["a.md"]}
        )
    fid = repo.add_feedback(run.id, rating, correction=correction)
    if approve:
        repo.review_feedback(fid, True)
    return fid


def test_unapproved_feedback_cannot_be_staged(env):
    svc, _, _ = env
    with pytest.raises(LearningError, match="approve"):
        svc.stage(rag_feedback(approve=False), knowledge=True)
    with pytest.raises(LearningError, match="at least one"):
        svc.stage(rag_feedback())


def test_review_only_works_on_pending_feedback(env):
    svc, _, _ = env
    fid = rag_feedback(approve=False)
    assert svc.review(fid, True).review_status == "approved"
    with pytest.raises(LearningError, match="already approved"):
        svc.review(fid, False)


def test_staging_knowledge_and_a_matching_regression_row(env):
    svc, _, _ = env
    fid = rag_feedback()
    svc.stage(fid, knowledge=True, regression=True, must_include=[["8 percent"]])
    docs, rows = svc.staged_docs(), svc.staged_rows()
    path = f"learned/fb_{fid[:12]}.md"
    assert list(docs) == [path] and "Verified answer: Tax is 8 percent" in docs[path]
    case = parse_rag(rows[0])
    assert case.expected_chunks[0] == {"source": path, "contains": f"LEARNED-{fid[:12]}"}
    with pytest.raises(LearningError, match="already staged"):
        svc.stage(fid, knowledge=True)


def test_knowledge_needs_a_correction_and_a_rag_run(env):
    svc, _, _ = env
    with pytest.raises(LearningError, match="correct"):
        svc.stage(rag_feedback("reject", None), knowledge=True)


def test_release_needs_a_passing_check_for_exactly_this_set(env):
    svc, calls, tmp = env
    svc.stage(rag_feedback(), knowledge=True, regression=True)
    with pytest.raises(LearningError, match="learn check"):
        svc.release()
    repo.save_check(svc.staged_hash(), False, False, {})
    with pytest.raises(LearningError, match="FAILED"):
        svc.release()

    repo.save_check(svc.staged_hash(), True, False, {})
    svc.stage(rag_feedback(), knowledge=True)  # the set changed: old check is void
    with pytest.raises(LearningError, match="learn check"):
        svc.release()

    repo.save_check(svc.staged_hash(), True, False, {})
    done = svc.release()
    assert len(done["knowledge"]) == 2 and calls == [1]
    first = (tmp / "kb" / done["knowledge"][0]).read_text()
    assert first.startswith("# Verified answers")
    rows = [json.loads(line) for line in (tmp / "fb.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and svc.staged() == []
    with pytest.raises(LearningError, match="nothing is staged"):
        svc.release()


def test_abstain_rows_need_the_llm_check(env):
    svc, calls, tmp = env
    with start_run("rag_query", input={"question": "Weather in Paris?"}) as run:
        run.set_output({"answer": "Sunny", "abstained": False})
    fid = repo.add_feedback(run.id, "reject")
    repo.review_feedback(fid, True)
    svc.stage(fid, regression=True, expect="abstain", forbid=("sunny",))
    repo.save_check(svc.staged_hash(), True, False, {})
    with pytest.raises(LearningError, match="--with-rag"):
        svc.release()
    repo.save_check(svc.staged_hash(), True, True, {})
    svc.release()
    row = json.loads((tmp / "fb.jsonl").read_text())
    assert row["answerable"] is False and row["must_not_include"] == ["sunny"] and calls == []


def test_rollback_removes_the_file_the_row_and_the_chunks(env):
    svc, calls, tmp = env
    svc.stage(rag_feedback(), knowledge=True, regression=True)
    repo.save_check(svc.staged_hash(), True, False, {})
    done = svc.release()
    item = next(i for i in repo.list_learning_items(status="released") if i.action == "knowledge")
    assert svc.rollback(item.id) == "knowledge"
    assert not (tmp / "kb" / done["knowledge"][0]).exists() and calls == [1, 1]
    regression = next(
        i for i in repo.list_learning_items(status="released") if i.action == "regression"
    )
    svc.rollback(regression.id)
    assert not (tmp / "fb.jsonl").exists()  # the last row removes the file


def test_unstage_discards_before_release(env):
    svc, _, _ = env
    svc.stage(rag_feedback(), knowledge=True)
    svc.unstage(svc.staged()[0].id)
    assert svc.staged() == []


def agent_feedback(tmp, status="passed"):
    with start_run(
        "agent_task", input={"thread_id": "t", "task": "Write a test for TC-LOGIN-005"}
    ) as run:
        with span("tool", "draft_change", input={}) as sp:
            sp.set_output({"proposal_id": PID})
        run.set_output({"status": "awaiting_approval", "tools": ["draft_change"]})
    folder = tmp / "proposals" / PID
    folder.mkdir(parents=True)
    (folder / "proposal.json").write_text(
        json.dumps({"files": {"tests/ui/test_x.py": TEST_CODE}, "validation": {"status": status}})
    )
    fid = repo.add_feedback(run.id, "accept")
    repo.review_feedback(fid, True)
    return fid


def test_examples_come_from_validated_proposals_and_feed_similar_tasks(env):
    svc, _, tmp = env
    svc.stage(agent_feedback(tmp), example=True, skill="generate_tests")
    assert svc.release()["examples"] == 1  # inert items need no A/B check
    store = ExampleStore(k=2, max_chars=3000)
    block = store.block_for("generate_tests", "write a test for TC-LOGIN-005 empty username")
    assert "<approved_examples>" in block and "tests/ui/test_x.py" in block
    assert store.block_for("add_api_cases", "write a test for TC-LOGIN-005") == ""
    assert store.block_for("generate_tests", "bake a chocolate cake") == ""
    assert store.block_for("generate_tests", "write a test for the cart badge") == ""
    assert ExampleStore(k=0).block_for("generate_tests", "write a test") == ""


def test_failed_proposals_cannot_become_examples(env):
    svc, _, tmp = env
    with pytest.raises(LearningError, match="validation passed"):
        svc.stage(agent_feedback(tmp, "failed"), example=True, skill="generate_tests")
