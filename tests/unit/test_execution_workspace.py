import os
import shutil
import time

import pytest

from qa_platform.core.errors import ExecutionError
from qa_platform.execution.workspace import WorkspaceManager, check_writable

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(shutil.which("git") is None, reason="git not installed"),
]


@pytest.fixture
def mgr(target_repo, tmp_path):
    return WorkspaceManager(target_repo, tmp_path / "ws")


def test_workspace_contains_committed_files_only(mgr):
    ws = mgr.create()
    assert (ws.path / "tests/ui/test_login.py").exists()
    assert not (ws.path / ".env").exists()  # ignored files never reach the sandbox
    mgr.remove(ws)
    assert not ws.path.exists()


def test_temporary_cleans_up_even_on_error(mgr):
    with pytest.raises(RuntimeError), mgr.temporary() as ws:
        raise RuntimeError("boom")
    assert not ws.path.exists()


@pytest.mark.parametrize("ref", ["--upload-pack=evil", "-x", "no spaces", ""])
def test_dangerous_refs_are_rejected(mgr, ref):
    if ref == "":
        ref = "!"  # empty means HEAD, so use another invalid value
    with pytest.raises(ExecutionError):
        mgr.create(ref)


def test_unknown_ref_gives_a_clear_error(mgr):
    with pytest.raises(ExecutionError, match="git rev-parse failed"):
        mgr.create("does-not-exist")


def test_agent_branch_workspace(mgr):
    ws = mgr.create("HEAD", branch="qa-agent/t1")
    assert "qa-agent/t1" in mgr._git("branch", "--list", "qa-agent/t1")
    mgr.remove(ws, delete_branch=True)
    assert mgr._git("branch", "--list", "qa-agent/t1") == ""
    with pytest.raises(ExecutionError, match="Branch must look like"):
        mgr.create("HEAD", branch="main")


def test_dirty_detection(mgr, target_repo):
    assert not mgr.is_dirty()
    (target_repo / "tests/ui/test_new.py").write_text("x = 1\n")
    assert mgr.is_dirty()


def test_resolve_refuses_escapes(mgr):
    with mgr.temporary() as ws:
        assert ws.resolve("tests/ui/test_login.py").exists()
        with pytest.raises(ExecutionError):
            ws.resolve("../outside.txt")
        (ws.path / "link").symlink_to("/etc")
        with pytest.raises(ExecutionError):
            ws.resolve("link/passwd")


@pytest.mark.parametrize(
    "path", ["tests/ui/test_x.py", "framework/pages/p.py", "test_data/api/x/cases.json"]
)
def test_writable_paths(path):
    assert check_writable(path) == path


@pytest.mark.parametrize(
    "path",
    [
        ".github/workflows/ci.yml",
        ".env",
        "tests/.env.local",
        "../x.py",
        "/etc/passwd",
        "conftest.py",
        "config/qa.yaml",
        "tests/key.pem",
        ".git/config",
    ],
)
def test_forbidden_paths(path):
    with pytest.raises(ExecutionError):
        check_writable(path)


def test_stale_workspaces_are_cleaned(mgr):
    old = mgr.root / "old"
    old.mkdir(parents=True)
    past = time.time() - 48 * 3600
    os.utime(old, (past, past))
    assert mgr.cleanup_stale(24) == ["old"]
    assert not old.exists()


@pytest.mark.parametrize("path", ["tests/conftest.py", "tests/ui/conftest.py"])
def test_conftest_files_are_never_writable(path):
    with pytest.raises(ExecutionError):
        check_writable(path)


@pytest.mark.parametrize(
    "path", ["tests/ui/test_x.py", "framework", "config/environments/qa.yaml", "pytest.ini", ""]
)
def test_readable_paths(path):
    from qa_platform.execution.workspace import check_readable

    assert check_readable(path) == path


@pytest.mark.parametrize(
    "path", [".env", ".git/config", "../x", "/etc/passwd", ".gitignore", "tests/key.pem"]
)
def test_unreadable_paths(path):
    from qa_platform.execution.workspace import check_readable

    with pytest.raises(ExecutionError):
        check_readable(path)
