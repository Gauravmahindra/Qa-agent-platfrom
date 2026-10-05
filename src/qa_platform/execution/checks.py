"""Static checks on files an agent proposes. Cheap, deterministic, no LLM."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from qa_platform.core.errors import ExecutionError
from qa_platform.execution.workspace import DEFAULT_WRITABLE, check_writable

MAX_FILES = 10
MAX_FILE_CHARS = 30_000
MAX_TOTAL_CHARS = 100_000
ALLOWED_SUFFIXES = frozenset({".py", ".json", ".md", ".txt", ".yaml", ".yml"})

FORBIDDEN_IMPORTS = frozenset({"subprocess", "socket", "ctypes", "pickle"})
FORBIDDEN_CALLS = frozenset(
    {
        "eval",
        "exec",
        "__import__",
        "os.system",
        "os.popen",
        "os.remove",
        "os.unlink",
        "os.rmdir",
        "shutil.rmtree",
    }
)
_SELECTOR = re.compile(r"\.locator\(|\bget_by_\w+\(|query_selector")


@dataclass(frozen=True)
class FileChange:
    path: str
    content: str


@dataclass
class CheckReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)  # normalised path -> normalised text


def normalize_content(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").rstrip() + "\n"


def _dotted(node: ast.expr) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _check_python(path: str, content: str, report: CheckReport) -> None:
    try:
        tree = ast.parse(content)
    except SyntaxError as exc:
        report.errors.append(f"{path}: syntax error on line {exc.lineno}: {exc.msg}")
        return
    for node in ast.walk(tree):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules = [node.module]
        for module in modules:
            if module.split(".")[0] in FORBIDDEN_IMPORTS:
                report.errors.append(f"{path}: importing '{module}' is not allowed")
            if module.split(".")[-1] == "conftest":
                report.errors.append(
                    f"{path}: never import from conftest. Fixtures are injected by parameter name."
                )
        if isinstance(node, ast.Call) and _dotted(node.func) in FORBIDDEN_CALLS:
            report.errors.append(f"{path}: calling {_dotted(node.func)}() is not allowed")

    name = PurePosixPath(path).name
    if path.startswith("tests/") and name.startswith("test_"):
        if re.search(r"pytest\.mark\.(skip|skipif|xfail)|pytest\.(skip|xfail)\(", content):
            report.warnings.append(f"{path}: skip/xfail used. A skipped test verifies nothing")
        if not re.search(r"^\s*(async\s+)?def test_", content, re.MULTILINE):
            report.warnings.append(f"{path}: no test functions found")
        if "pytest.mark.smoke" not in content and "pytest.mark.regression" not in content:
            report.warnings.append(f"{path}: no smoke/regression marker on any test")
        if "time.sleep" in content:
            report.warnings.append(f"{path}: time.sleep used. Use expect() auto-waiting")
        if path.startswith("tests/ui/") and _SELECTOR.search(content):
            report.warnings.append(f"{path}: selectors in a test. They belong in page objects")


def static_check(files: list[FileChange], allow: tuple[str, ...] = DEFAULT_WRITABLE) -> CheckReport:
    report = CheckReport()
    if not files:
        report.errors.append("no files given")
    if len(files) > MAX_FILES:
        report.errors.append(f"too many files ({len(files)}). Maximum is {MAX_FILES}")
    total = 0
    for change in files[:MAX_FILES]:
        try:
            path = check_writable(change.path, allow)
        except ExecutionError as exc:
            report.errors.append(str(exc))
            continue
        if path in report.files:
            report.errors.append(f"{path}: listed twice")
            continue
        if not change.content.strip():
            report.errors.append(f"{path}: empty content")
            continue
        content = normalize_content(change.content)
        if len(content) > MAX_FILE_CHARS:
            report.errors.append(f"{path}: larger than {MAX_FILE_CHARS} characters")
            continue
        total += len(content)
        suffix = PurePosixPath(path).suffix
        if suffix not in ALLOWED_SUFFIXES:
            report.errors.append(f"{path}: file type '{suffix or 'none'}' is not allowed")
            continue
        report.files[path] = content
        if suffix == ".py":
            _check_python(path, content, report)
        elif suffix == ".json":
            try:
                json.loads(content)
            except ValueError as exc:
                report.errors.append(f"{path}: invalid JSON ({exc})")
    if total > MAX_TOTAL_CHARS:
        report.errors.append(f"total size above {MAX_TOTAL_CHARS} characters")
    return report
