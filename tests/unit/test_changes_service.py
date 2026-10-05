import shutil

import pytest

from qa_platform.core.errors import ChangeRejectedError, ExecutionError
from qa_platform.execution.changes import API_TEST_FILE, ChangeService
from qa_platform.execution.checks import FileChange

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(shutil.which("git") is None, reason="git not installed"),
]
NEW_TEST = "import pytest\n\n\n@pytest.mark.smoke\ndef test_generated():\n    assert 1 + 1 == 2\n"
BAD_TEST = "import pytest\n\n\n@pytest.mark.smoke\ndef test_bad():\n    assert 1 == 2, 'nope'\n"
PATH = "tests/ui/test_generated.py"


@pytest.fixture
def changes(exec_service, tmp_path):
    return ChangeService(exec_service, tmp_path / "proposals")


def draft(changes, content=NEW_TEST, path=PATH, **kwargs):
    return changes.draft("Add generated test", [FileChange(path, content)], **kwargs)


def test_draft_validates_in_a_sandbox_and_leaves_the_repo_untouched(changes, target_repo):
    result = draft(changes)
    assert result["validation"]["status"] == "passed"
    assert result["validation"]["total"] == 1
    assert result["files"][0] == {"path": PATH, "new": True, "added": 6, "removed": 0}
    assert not (target_repo / PATH).exists()
    assert changes.workspaces._git("branch", "--list", "qa-agent/*") == ""


def test_failing_tests_block_apply(changes):
    result = draft(changes, BAD_TEST, path="tests/ui/test_bad.py")
    assert result["validation"]["status"] == "failed"
    assert "Fix the files" in result["next_step"]
    with pytest.raises(ChangeRejectedError) as exc:
        changes.apply(result["proposal_id"])
    assert exc.value.code == "validation_not_passed"


def test_static_problems_are_retryable_and_store_nothing(changes, tmp_path):
    with pytest.raises(ChangeRejectedError) as exc:
        draft(changes, "import subprocess\n")
    assert exc.value.code == "static_check_failed" and exc.value.retryable
    assert not (tmp_path / "proposals").exists()


def test_a_change_identical_to_the_repo_is_rejected(changes, target_repo):
    same = (target_repo / "tests/ui/test_envcheck.py").read_text()
    with pytest.raises(ChangeRejectedError) as exc:
        draft(changes, same, path="tests/ui/test_envcheck.py")
    assert exc.value.code == "no_changes"


def test_modifying_a_file_shows_a_diff_and_runs_the_named_tests(changes, target_repo):
    path = "tests/ui/test_login.py"
    new = (
        (target_repo / path)
        .read_text()
        .replace("assert 1 == 2, 'expected 1 but was 2'", "assert 1 == 1")
    )
    result = draft(changes, new, path=path, node_ids=(f"{path}::test_always_fails",))
    assert result["validation"]["status"] == "passed"
    assert result["files"][0]["new"] is False
    assert (result["files"][0]["added"], result["files"][0]["removed"]) == (1, 1)


def test_data_only_changes_are_marked_skipped(changes):
    result = draft(changes, "[]", path="test_data/other/data.json")
    assert result["validation"]["status"] == "skipped"
    assert "node_ids" in result["validation"]["reason"]


def test_api_data_changes_are_validated_without_the_model_asking(changes, monkeypatch):
    seen = {}
    real = changes.execution.run_tests

    def spy(spec, overlay=None):
        seen["spec"] = spec
        return real(spec, overlay)

    monkeypatch.setattr(changes.execution, "run_tests", spy)
    draft(changes, "[]", path="test_data/api/get_post/cases.json")
    assert seen["spec"].node_ids == (API_TEST_FILE,) and seen["spec"].keyword == "get_post"


def test_apply_creates_a_branch_and_never_touches_the_working_copy(changes):
    git = changes.workspaces._git
    pid = draft(changes)["proposal_id"]
    head = git("rev-parse", "HEAD")

    out = changes.apply(pid)

    assert out["branch"].startswith("qa-agent/add-generated-test-")
    assert git("rev-parse", "HEAD") == head
    assert git("status", "--porcelain") == ""
    assert git("show", f"{out['branch']}:{PATH}") == NEW_TEST.strip()
    assert git("log", "-1", "--format=%an", out["branch"]) == "qa-agent"
    assert not any(changes.workspaces.root.iterdir())  # checkout removed
    with pytest.raises(ChangeRejectedError) as exc:
        changes.apply(pid)
    assert exc.value.code == "already_applied"


def test_unknown_and_malformed_proposal_ids(changes):
    with pytest.raises(ChangeRejectedError) as exc:
        changes.apply("a" * 32)
    assert exc.value.code == "not_found"
    with pytest.raises(ChangeRejectedError) as exc:
        changes.apply("../../etc")
    assert exc.value.code == "invalid_arguments"


def test_preview_is_what_a_human_needs_to_decide(changes):
    text = changes.preview(draft(changes)["proposal_id"])
    for expected in ("Add generated test", "PASSED: 1 of 1", "qa-agent/", "+def test_generated"):
        assert expected in text


def test_browse_files_folders_and_the_root(changes):
    f = changes.browse("tests/ui/test_login.py")
    assert f["type"] == "file" and "def test_valid_login" in f["content"]
    assert f["next_start_line"] is None
    assert changes.browse("tests/ui/test_login.py", start_line=3)["start_line"] == 3
    assert "tests/ui/test_login.py" in changes.browse("tests/ui")["files"]
    root = changes.browse("")
    assert "tests/ui/test_login.py" in root["files"] and ".gitignore" not in root["files"]


def test_browse_refuses_secrets_escapes_and_missing_files(changes):
    for bad in (".env", ".git/config", "../x", ".gitignore"):
        with pytest.raises(ExecutionError):
            changes.browse(bad)
    with pytest.raises(ChangeRejectedError) as exc:
        changes.browse("tests/ui/nope.py")
    assert exc.value.code == "not_found"


def test_a_skipped_test_does_not_count_as_validated(changes):
    code = (
        "import pytest\n\n\n@pytest.mark.smoke\n@pytest.mark.skip(reason='x')\n"
        "def test_s():\n    assert True\n"
    )
    result = draft(changes, code, path="tests/ui/test_skipped.py")
    assert result["validation"]["status"] == "no_tests"
    assert any("skip" in w for w in result["warnings"])
    with pytest.raises(ChangeRejectedError):
        changes.apply(result["proposal_id"])
