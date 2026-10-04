"""Data objects for test execution. Named RunSpec/CaseResult (not Test*) on purpose:
pytest tries to collect classes whose names start with 'Test'."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class RunSpec:
    """What to run. Every field is validated against an allowlist before use."""

    target: str = "ui"  # ui | api | all
    suite: str = "smoke"  # smoke | regression | login | all
    env: str | None = None  # must match a config/environments/*.yaml name
    browser: str = "chromium"
    shots: str = "failure"
    common_cases: bool = False
    workers: int = 1  # >1 uses pytest-xdist (-n)
    keyword: str | None = None  # pytest -k expression
    node_ids: tuple[str, ...] = ()  # exact tests, e.g. tests/ui/test_login.py::test_x
    ref: str | None = None  # git ref; default from settings
    timeout_s: int | None = None


@dataclass
class CaseResult:
    nodeid: str
    status: str  # passed | failed | error | skipped
    duration_s: float
    message: str = ""  # one-line reason
    detail: str = ""  # tail of the failure text (assertions are at the end)


@dataclass
class RunResult:
    run_id: str
    status: str  # passed | failed | no_tests | error | timeout
    exit_code: int | None
    duration_s: float
    commit: str
    ref: str
    command: list[str]
    cases: list[CaseResult] = field(default_factory=list)
    artifacts_dir: str | None = None
    stdout_tail: str = ""
    stderr_tail: str = ""
    note: str | None = None

    def _count(self, status: str) -> int:
        return sum(1 for c in self.cases if c.status == status)

    @property
    def total(self) -> int:
        return len(self.cases)

    @property
    def passed(self) -> int:
        return self._count("passed")

    @property
    def failed(self) -> int:
        return self._count("failed")

    @property
    def errors(self) -> int:
        return self._count("error")

    @property
    def skipped(self) -> int:
        return self._count("skipped")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.update(
            total=self.total,
            passed=self.passed,
            failed=self.failed,
            errors=self.errors,
            skipped=self.skipped,
        )
        return data

    def brief(self) -> dict[str, Any]:
        """Small version stored on the traced run."""
        return {
            "run_id": self.run_id,
            "status": self.status,
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "errors": self.errors,
            "failed_tests": [c.nodeid for c in self.cases if c.status in ("failed", "error")],
        }

    def summary(self) -> str:
        head = (
            f"status={self.status} exit={self.exit_code} total={self.total} "
            f"passed={self.passed} failed={self.failed} errors={self.errors} "
            f"skipped={self.skipped} ({self.duration_s:.1f}s) commit={self.commit[:8]}"
        )
        lines = [head]
        for case in self.cases:
            if case.status in ("failed", "error"):
                lines.append(f"  {case.status.upper()} {case.nodeid}: {case.message}")
        if self.note:
            lines.append(f"note: {self.note}")
        return "\n".join(lines)
