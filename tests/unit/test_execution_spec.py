from pathlib import Path

import pytest

from qa_platform.core.errors import ExecutionError
from qa_platform.execution.models import RunSpec
from qa_platform.execution.spec import build_command, build_env, validate_spec

pytestmark = pytest.mark.unit
ENVS = ["dev", "qa"]


def test_defaults_are_valid():
    validate_spec(RunSpec(), ENVS, 4)


def test_exact_test_ids_are_allowed():
    spec = RunSpec(node_ids=("tests/ui/test_login.py::TestLogin::test_x[chromium]",))
    validate_spec(spec, ENVS, 4)


@pytest.mark.parametrize(
    ("kwargs", "fragment"),
    [
        ({"suite": "nightly"}, "suite"),
        ({"target": "mobile"}, "target"),
        ({"browser": "ie"}, "browser"),
        ({"shots": "always"}, "shots"),
        ({"workers": 0}, "workers"),
        ({"workers": 99}, "workers"),
        ({"env": "prod"}, "env"),
        ({"env": "../qa"}, "env"),
        ({"keyword": "x; rm -rf /"}, "keyword"),
        ({"keyword": "-x"}, "keyword"),
        ({"node_ids": ("../../etc/passwd",)}, "node id"),
        ({"node_ids": ("tests/../x.py",)}, "node id"),
        ({"ref": "--upload-pack=evil"}, "ref"),
        ({"timeout_s": 0}, "timeout"),
    ],
)
def test_invalid_specs_are_rejected(kwargs, fragment):
    with pytest.raises(ExecutionError, match=fragment):
        validate_spec(RunSpec(**kwargs), ENVS, 4)


def test_all_problems_are_reported_together():
    with pytest.raises(ExecutionError) as exc:
        validate_spec(RunSpec(suite="x", browser="y"), ENVS, 4)
    assert "suite" in str(exc.value) and "browser" in str(exc.value)


def test_ui_command():
    cmd = build_command(RunSpec(suite="smoke", env="qa"), Path("/v/bin/python"), Path("/r/j.xml"))
    assert cmd[:4] == ["/v/bin/python", "-m", "pytest", "-p"]
    m_idx = cmd.index("-m", 2)
    assert cmd[m_idx : m_idx + 2] == ["-m", "smoke"]
    assert "--browser" in cmd and "chromium" in cmd and "tests/ui" in cmd
    assert "-n" not in cmd and "--junitxml=/r/j.xml" in cmd


def test_api_command_has_no_browser_and_supports_workers():
    spec = RunSpec(target="api", suite="all", workers=3, common_cases=True)
    cmd = build_command(spec, Path("p"), Path("j.xml"))
    assert "--browser" not in cmd and "-m" not in cmd[3:]
    assert cmd[cmd.index("-n") + 1] == "3"
    assert cmd[cmd.index("--common-cases") + 1] == "true"
    assert cmd[-1] == "tests/api"


def test_environment_is_an_allowlist(tmp_path):
    (tmp_path / ".env").write_text("FROM_FILE=1\n")
    env = build_env(
        tmp_path,
        Path("/venv/bin/python"),
        ["KEEP"],
        {"PATH": "/usr/bin", "HOME": "/h", "SECRET_KEY": "x", "KEEP": "y"},
    )
    assert env["FROM_FILE"] == "1" and env["KEEP"] == "y" and env["HOME"] == "/h"
    assert "SECRET_KEY" not in env
    assert env["PATH"].startswith("/venv/bin")
