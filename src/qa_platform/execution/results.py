"""JUnit XML -> structured results."""

from __future__ import annotations

from pathlib import Path

from defusedxml import ElementTree as ET

from qa_platform.execution.models import CaseResult

DETAIL_CHARS = 1500
_STATUS = {"failure": "failed", "error": "error", "skipped": "skipped"}


def nodeid_from(classname: str, name: str) -> str:
    """tests.ui.test_login.TestLogin + test_x[chromium]
    -> tests/ui/test_login.py::TestLogin::test_x[chromium]"""
    if not classname:
        if name.startswith("tests.") and "/" not in name and "::" not in name:
            return name.replace(".", "/") + ".py"  # collection errors use dotted names
        return name
    parts = classname.split(".")
    module_end = max((i for i, p in enumerate(parts) if p.startswith("test_")), default=None)
    if module_end is None:
        return f"{'/'.join(parts)}.py::{name}"
    module = "/".join(parts[: module_end + 1]) + ".py"
    return "::".join([module, *parts[module_end + 1 :], name])


def parse_junit(path: Path) -> list[CaseResult]:
    if not path.exists():
        return []
    try:
        root = ET.parse(str(path)).getroot()
    except (ET.ParseError, ValueError):  # ValueError covers defusedxml's rejections
        return []
    cases: list[CaseResult] = []
    for tc in root.iter("testcase"):
        status, message, detail = "passed", "", ""
        for child in tc:
            if child.tag in _STATUS:
                status = _STATUS[child.tag]
                message = " ".join((child.get("message") or "").split())[:300]
                detail = (child.text or "")[-DETAIL_CHARS:]
                break
        cases.append(
            CaseResult(
                nodeid=nodeid_from(tc.get("classname", ""), tc.get("name", "")),
                status=status,
                duration_s=float(tc.get("time") or 0.0),
                message=message,
                detail=detail,
            )
        )
    return cases


def derive_status(exit_code: int | None, timed_out: bool) -> str:
    """pytest exit codes: 0 passed, 1 tests failed, 2-4 could not run, 5 nothing collected."""
    if timed_out:
        return "timeout"
    return {0: "passed", 1: "failed", 5: "no_tests"}.get(exit_code, "error")  # type: ignore[arg-type]


def error_excerpt(text: str, max_lines: int = 12) -> str:
    """The pytest 'E   ...' lines (the actual reasons), falling back to the last lines."""
    lines = text.splitlines()
    reasons = [ln.strip() for ln in lines if ln.startswith("E ")]
    chosen = reasons[:max_lines] or lines[-max_lines:]
    return " | ".join(chosen)[:600]
