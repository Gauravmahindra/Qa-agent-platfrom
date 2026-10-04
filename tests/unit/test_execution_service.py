import shutil
from pathlib import Path

import pytest

from qa_platform.core.errors import ExecutionError
from qa_platform.execution.models import RunSpec
from qa_platform.storage import repository as repo

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(shutil.which("git") is None, reason="git not installed"),
]


def test_smoke_run_passes_and_collects_artifacts(exec_service):
    result = exec_service.run_tests(RunSpec(target="ui", suite="smoke", env="qa"))
    assert result.status == "passed"
    assert (result.total, result.passed) == (3, 3)
    assert "tests/ui/test_login.py::TestGroup::test_param[1]" in [c.nodeid for c in result.cases]
    assert (Path(result.artifacts_dir) / "reports" / "hello.txt").read_text() == "hi"
    assert not any(exec_service.workspaces.root.iterdir())  # sandbox removed


def test_failures_carry_names_and_assertion_text(exec_service):
    result = exec_service.run_tests(RunSpec(target="ui", suite="regression"))
    assert result.status == "failed"
    assert (result.passed, result.failed) == (1, 1)  # env check passes, always_fails fails
    bad = next(c for c in result.cases if c.status == "failed")
    assert bad.nodeid == "tests/ui/test_login.py::test_always_fails"
    assert "expected 1 but was 2" in bad.detail
    assert "FAILED tests/ui/test_login.py::test_always_fails" in result.summary()


def test_environment_is_scrubbed_but_dotenv_and_passthrough_arrive(exec_service):
    # test_environment_is_scrubbed asserts all four conditions inside the sandbox
    result = exec_service.run_tests(RunSpec(target="ui", suite="regression", keyword="scrubbed"))
    assert result.status == "passed", result.summary()


def test_api_target_runs_only_api_tests(exec_service):
    result = exec_service.run_tests(RunSpec(target="api", suite="smoke"))
    assert [c.nodeid for c in result.cases] == ["tests/api/test_api.py::test_api_ok"]


def test_empty_selection_is_no_tests_not_an_error(exec_service):
    result = exec_service.run_tests(RunSpec(target="api", suite="login"))
    assert result.status == "no_tests"
    assert "No tests matched" in result.note


def test_timeout_kills_the_run(exec_service):
    result = exec_service.run_tests(RunSpec(target="ui", suite="login", timeout_s=3))
    assert result.status == "timeout"
    assert result.duration_s < 30
    assert "Timed out" in result.note


def test_node_ids_select_exact_tests(exec_service):
    spec = RunSpec(node_ids=("tests/ui/test_login.py::test_valid_login",), suite="all")
    result = exec_service.run_tests(spec)
    assert (result.status, result.total) == ("passed", 1)


def test_unknown_env_is_rejected_before_anything_runs(exec_service):
    with pytest.raises(ExecutionError, match="not available"):
        exec_service.run_tests(RunSpec(env="prod"))
    assert not exec_service.runs_dir.exists()


def test_pytest_usage_errors_become_error_status(exec_service):
    # an unknown marker with --strict-markers off still runs; force a real failure instead
    result = exec_service.run_tests(RunSpec(node_ids=("tests/ui/missing_file.py",), suite="all"))
    assert result.status == "error"
    assert result.note


def test_dirty_repo_is_flagged(exec_service, target_repo):
    (target_repo / "tests/ui/test_unsaved.py").write_text("x = 1\n")
    result = exec_service.run_tests(RunSpec(suite="smoke"))
    assert "uncommitted" in result.note


def test_run_is_traced_and_result_is_retrievable(exec_service):
    result = exec_service.run_tests(RunSpec(suite="smoke"))
    record = repo.find_run(result.run_id)
    assert record.kind == "test_execution"
    assert record.output["status"] == "passed"
    assert exec_service.get_result(result.run_id)["total"] == 3
    with pytest.raises(ExecutionError):
        exec_service.get_result("../../etc/passwd")


def test_list_tests_returns_selected_node_ids(exec_service):
    ids = exec_service.list_tests(RunSpec(target="ui", suite="smoke"))
    assert len(ids) == 3
    assert "tests/ui/test_login.py::test_valid_login" in ids
    assert not any(exec_service.workspaces.root.iterdir())  # sandbox removed


def test_list_tests_empty_selection_is_an_empty_list(exec_service):
    assert exec_service.list_tests(RunSpec(target="api", suite="login")) == []
