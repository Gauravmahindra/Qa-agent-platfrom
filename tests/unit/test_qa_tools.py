from typing import get_args

import pytest

from qa_platform.execution.models import CaseResult, RunResult
from qa_platform.execution.spec import BROWSERS, SHOTS, SUITES, TARGET_PATHS
from qa_platform.knowledge.models import RetrievedChunk
from qa_platform.knowledge.rag import Citation, RagAnswer
from qa_platform.tools.qa_tools import RunTestsArgs, Services, build_registry

pytestmark = pytest.mark.unit
RUN_ID = "a" * 32


def make_result(status="failed"):
    cases = [
        CaseResult("tests/ui/test_a.py::test_ok", "passed", 0.1),
        CaseResult("tests/ui/test_a.py::test_bad", "failed", 0.2, "assert 1 == 2", "E assert 1==2"),
    ]
    return RunResult(
        run_id=RUN_ID,
        status=status,
        exit_code=1,
        duration_s=1.5,
        commit="b" * 40,
        ref="HEAD",
        command=["x"],
        cases=cases,
    )


class FakeExecution:
    def __init__(self):
        self.specs = []
        self.stored = {RUN_ID: make_result().to_dict()}
        self.tests = [
            "tests/ui/test_a.py::test_one",
            "tests/ui/test_a.py::test_two",
            "tests/api/test_b.py::test_three",
        ]

    def run_tests(self, spec):
        self.specs.append(spec)
        return make_result()

    def list_tests(self, spec):
        self.specs.append(spec)
        return self.tests

    def get_result(self, run_id):
        return self.stored.get(run_id)


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, query, top_k=None, source_type=None):
        return self.chunks


class FakeRag:
    def ask(self, question, top_k=None, source_type=None):
        cite = Citation(1, "a.md", "Codes", "snippet")
        return RagAnswer("r1", question, "Use 404 [1].", [cite])


@pytest.fixture
def ex():
    return FakeExecution()


def registry(ex, chunks=()):
    services = Services(
        execution=lambda: ex, retriever=lambda: FakeRetriever(list(chunks)), rag=lambda: FakeRag()
    )
    return build_registry(services)


def test_catalogue_and_risk_levels(ex):
    reg = registry(ex)
    assert reg.names() == [
        "search_knowledge",
        "ask_knowledge",
        "list_tests",
        "run_tests",
        "get_run_result",
        "browse_repo",
        "draft_change",
        "apply_change",
    ]
    assert reg.get("apply_change").risk.value == "write"
    assert reg.get("apply_change").preview is not None
    assert reg.get("draft_change").risk.value == "execute"


def test_schema_literals_match_the_execution_allowlists():
    fields = RunTestsArgs.model_fields
    assert set(get_args(fields["suite"].annotation)) == set(SUITES)
    assert set(get_args(fields["browser"].annotation)) == set(BROWSERS)
    assert set(get_args(fields["shots"].annotation)) == set(SHOTS)
    assert set(get_args(fields["target"].annotation)) == set(TARGET_PATHS)


def test_failing_tests_are_data_not_a_tool_error(ex):
    result = registry(ex).call("run_tests", {"suite": "smoke", "env": "qa"})
    assert result.ok
    assert result.data["status"] == "failed"
    assert result.data["failures"][0]["test"] == "tests/ui/test_a.py::test_bad"
    assert (ex.specs[0].suite, ex.specs[0].env, ex.specs[0].browser) == ("smoke", "qa", "chromium")


def test_invalid_enum_never_reaches_the_service(ex):
    result = registry(ex).call("run_tests", {"suite": "nightly"})
    assert result.error.code == "invalid_arguments" and "suite" in result.error.message
    assert ex.specs == []


def test_get_run_result_summary_detail_and_errors(ex):
    reg = registry(ex)
    summary = reg.call("get_run_result", {"run_id": RUN_ID})
    assert summary.data["failed"] == 1 and summary.data["commit"] == "b" * 8

    detail = reg.call(
        "get_run_result", {"run_id": RUN_ID, "nodeid": "tests/ui/test_a.py::test_bad"}
    )
    assert detail.data["detail"] == "E assert 1==2"

    assert reg.call("get_run_result", {"run_id": "c" * 32}).error.code == "not_found"
    missing = reg.call("get_run_result", {"run_id": RUN_ID, "nodeid": "tests/x.py::nope"})
    assert missing.error.code == "not_found"
    assert reg.call("get_run_result", {"run_id": "../../etc"}).error.code == "invalid_arguments"


def test_list_tests_groups_by_file(ex):
    data = registry(ex).call("list_tests", {"target": "all"}).data
    assert data["total"] == 3 and not data["truncated"]
    assert data["by_file"] == {"tests/ui/test_a.py": 2, "tests/api/test_b.py": 1}


def test_search_trims_passages(ex):
    chunk = RetrievedChunk("1", "x" * 5000, "a.md", "requirements", "H", 0.5)
    data = registry(ex, [chunk]).call("search_knowledge", {"query": "login"}).data
    assert data["count"] == 1 and len(data["results"][0]["text"]) == 700


def test_search_with_no_hits_explains_itself(ex):
    data = registry(ex).call("search_knowledge", {"query": "anything"}).data
    assert data["count"] == 0 and "hint" in data


def test_ask_knowledge_returns_citations(ex):
    data = registry(ex).call("ask_knowledge", {"question": "Which code is not found?"}).data
    assert data["citations"][0]["source"] == "a.md" and data["abstained"] is False
