import pytest

from qa_platform.execution.results import derive_status, nodeid_from, parse_junit

pytestmark = pytest.mark.unit

JUNIT = """<testsuites><testsuite name="pytest" tests="4">
<testcase classname="tests.ui.test_login.TestLogin" name="test_a[chromium]" time="0.5"/>
<testcase classname="tests.ui.test_login" name="test_b" time="0.1">
  <failure message="assert 1 == 2">E   assert 1 == 2</failure></testcase>
<testcase classname="tests.api.test_api" name="test_c" time="0.0">
  <skipped message="why"/></testcase>
<testcase classname="" name="tests/ui/broken.py" time="0">
  <error message="collection failed">ImportError</error></testcase>
</testsuite></testsuites>"""


def test_nodeids_are_rebuilt_from_junit_names():
    assert nodeid_from("tests.ui.test_login.TestLogin", "test_a[x]") == (
        "tests/ui/test_login.py::TestLogin::test_a[x]"
    )
    assert nodeid_from("tests.ui.test_login", "test_b") == "tests/ui/test_login.py::test_b"
    assert nodeid_from("", "tests/ui/broken.py") == "tests/ui/broken.py"


def test_statuses_and_messages_are_parsed(tmp_path):
    path = tmp_path / "j.xml"
    path.write_text(JUNIT)
    cases = parse_junit(path)
    assert [c.status for c in cases] == ["passed", "failed", "skipped", "error"]
    assert cases[1].message == "assert 1 == 2" and "E   assert" in cases[1].detail
    assert cases[0].nodeid == "tests/ui/test_login.py::TestLogin::test_a[chromium]"


def test_missing_or_broken_files_give_no_cases(tmp_path):
    assert parse_junit(tmp_path / "missing.xml") == []
    bad = tmp_path / "bad.xml"
    bad.write_text("<testsuite><oops")
    assert parse_junit(bad) == []


def test_entity_bombs_are_rejected(tmp_path):
    bomb = tmp_path / "bomb.xml"
    bomb.write_text(
        '<!DOCTYPE x [<!ENTITY a "aaaa">]><testsuite><testcase classname="t" name="&a;"/>'
        "</testsuite>"
    )
    assert parse_junit(bomb) == []


def test_error_excerpt_prefers_the_E_lines():
    from qa_platform.execution.results import error_excerpt

    text = "noise\nE   NameError: name 'expect' is not defined\nE   more\nfooter"
    assert error_excerpt(text).startswith("E   NameError")
    assert "footer" not in error_excerpt(text)


@pytest.mark.parametrize(
    ("code", "timed_out", "expected"),
    [
        (0, False, "passed"),
        (1, False, "failed"),
        (5, False, "no_tests"),
        (2, False, "error"),
        (4, False, "error"),
        (None, True, "timeout"),
    ],
)
def test_exit_codes_map_to_statuses(code, timed_out, expected):
    assert derive_status(code, timed_out) == expected
