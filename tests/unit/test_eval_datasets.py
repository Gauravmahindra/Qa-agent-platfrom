import pytest

from qa_platform.core.errors import EvaluationError
from qa_platform.evaluation import datasets as ds
from qa_platform.evaluation.fakes import SCENARIOS
from qa_platform.evaluation.gates import load_thresholds
from qa_platform.evaluation.paths import ROOT

pytestmark = pytest.mark.unit
TOOLS = {
    "search_knowledge",
    "ask_knowledge",
    "list_tests",
    "run_tests",
    "get_run_result",
    "browse_repo",
    "draft_change",
    "apply_change",
}


def test_rag_dataset_is_valid_and_points_at_real_document_text():
    _, cases = ds.load_rag_cases()
    assert len(cases) >= 15 and any(not c.answerable for c in cases)
    kb = ROOT / "knowledge_base"
    for case in cases:
        for chunk in case.expected_chunks:
            file = kb / chunk["source"]
            assert file.is_file(), f"{case.id}: {chunk['source']} is missing"
            if chunk.get("contains"):
                assert chunk["contains"].lower() in file.read_text(encoding="utf-8").lower(), (
                    f"{case.id}: '{chunk['contains']}' not found in {chunk['source']}"
                )


def test_agent_dataset_uses_known_tools_and_scenarios():
    _, cases = ds.load_agent_cases()
    for case in cases:
        assert case.scenario in SCENARIOS, case.id
        used = set(case.expected_tools) | set(case.forbidden_tools) | set(case.expected_order)
        used |= {t for g in case.expected_one_of for t in g} | set(case.expected_args or {})
        assert used <= TOOLS, f"{case.id}: unknown tools {used - TOOLS}"


def test_other_datasets_parse():
    assert len(ds.load_execution_cases()[1]) >= 5
    assert len(ds.load_generation_cases()[1]) >= 2
    calibration = ds.load_calibration_cases()[1]
    assert any(c.expected_pass for c in calibration)
    assert any(not c.expected_pass for c in calibration)


def test_thresholds_file_loads():
    suites, tolerance = load_thresholds()
    assert {"retrieval", "rag", "agent", "execution", "calibration"} <= set(suites)
    assert 0 < tolerance < 0.5


def write(tmp_path, lines):
    (tmp_path / "x.jsonl").write_text("\n".join(lines) + "\n")


def test_bad_datasets_are_rejected_with_a_location(tmp_path):
    write(tmp_path, ['{"id":"a"}', '{"id":"a"}'])
    with pytest.raises(EvaluationError, match="duplicate"):
        ds.load_dataset("x.jsonl", tmp_path)
    write(tmp_path, ['{"id":"a"}', "{oops"])
    with pytest.raises(EvaluationError, match="x.jsonl:2"):
        ds.load_dataset("x.jsonl", tmp_path)
    write(tmp_path, ['{"no_id": 1}'])
    with pytest.raises(EvaluationError, match="'id'"):
        ds.load_dataset("x.jsonl", tmp_path)


def test_rag_rows_are_validated():
    with pytest.raises(EvaluationError, match="expected_chunks"):
        ds.parse_rag({"id": "a", "question": "q", "answerable": True})
    with pytest.raises(EvaluationError, match="must not list"):
        ds.parse_rag(
            {
                "id": "a",
                "question": "q",
                "answerable": False,
                "expected_chunks": [{"source": "x.md"}],
            }
        )


def test_an_empty_or_missing_feedback_file_means_no_lessons(tmp_path):
    (tmp_path / "feedback_regressions.jsonl").write_text("\n")
    assert ds.load_feedback_cases(tmp_path)[1] == []
    assert not ds.feedback_file_has_cases(tmp_path)
    assert ds.load_feedback_cases(tmp_path / "nowhere")[1] == []
