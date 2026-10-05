import pytest

from qa_platform.execution.checks import FileChange, static_check

pytestmark = pytest.mark.unit
GOOD = "import pytest\n\n\n@pytest.mark.smoke\ndef test_x():\n    assert True\n"


def check(path, content):
    return static_check([FileChange(path, content)])


def test_valid_file_passes_and_is_normalised():
    report = check("tests/ui/test_new.py", GOOD + "\n\n\n")
    assert report.errors == [] and report.warnings == []
    assert report.files["tests/ui/test_new.py"] == GOOD


@pytest.mark.parametrize(
    ("path", "content", "fragment"),
    [
        ("tests/ui/test_a.py", "def broken(:\n", "syntax error"),
        ("tests/ui/test_a.py", "import subprocess\n", "subprocess"),
        ("tests/ui/test_a.py", "import os\nos.system('x')\n", "os.system"),
        ("tests/ui/test_a.py", "x = eval('1')\n", "eval"),
        ("tests/ui/test_a.py", "from conftest import soft\n", "never import from conftest"),
        ("tests/ui/test_a.py", "from Playwright.conftest import soft\n", "conftest"),
        (".github/workflows/ci.yml", "a: 1\n", "not allowed"),
        ("tests/conftest.py", "x = 1\n", "not allowed"),
        ("config/environments/qa.yaml", "a: 1\n", "outside the writable"),
        ("test_data/api/x/cases.json", "[1,", "invalid JSON"),
        ("tests/ui/data.bin", "abc", "not allowed"),
        ("tests/ui/test_a.py", "   \n", "empty"),
    ],
)
def test_problems_are_reported(path, content, fragment):
    report = check(path, content)
    assert any(fragment in e for e in report.errors), report.errors


def test_conventions_produce_warnings_not_errors():
    code = "import time\n\n\ndef test_a(page):\n    time.sleep(1)\n    page.locator('#x').click()\n"
    report = check("tests/ui/test_a.py", code)
    assert report.errors == []
    text = " ".join(report.warnings)
    assert "marker" in text and "time.sleep" in text and "selectors" in text


def test_limits():
    assert static_check([]).errors
    many = [FileChange(f"tests/ui/test_{i}.py", GOOD) for i in range(11)]
    assert any("too many" in e for e in static_check(many).errors)
    twice = [FileChange("tests/ui/test_a.py", GOOD)] * 2
    assert any("twice" in e for e in static_check(twice).errors)
