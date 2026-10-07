"""Execution accuracy against a golden repo whose test outcomes are known."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from qa_platform.core.errors import EvaluationError
from qa_platform.evaluation.common import run_cases
from qa_platform.evaluation.datasets import Dataset, ExecutionCase
from qa_platform.evaluation.metrics.execution import evaluate_execution
from qa_platform.evaluation.models import CaseResult, SuiteResult
from qa_platform.evaluation.paths import DATASETS
from qa_platform.execution.models import RunSpec
from qa_platform.execution.service import ExecutionService
from qa_platform.execution.workspace import WorkspaceManager
from qa_platform.observability.tracer import start_run

GOLDEN = DATASETS / "golden_repo"


def build_golden_repo(dest: Path) -> Path:
    repo = dest / "golden"
    shutil.copytree(
        GOLDEN, repo, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    )
    base = [
        "git",
        "-c",
        "user.name=eval",
        "-c",
        "user.email=eval@localhost",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=/dev/null",
    ]
    try:
        for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "golden repo"]):
            subprocess.run(
                [*base, *args], cwd=repo, check=True, capture_output=True, text=True, timeout=60
            )
    except FileNotFoundError:
        raise EvaluationError("git is not installed or not on PATH") from None
    except subprocess.CalledProcessError as exc:
        raise EvaluationError(f"could not build the golden repo: {exc.stderr[:300]}") from None
    return repo


def make_execution_service(repo: Path, work: Path) -> ExecutionService:
    return ExecutionService(
        repo=repo,
        python=Path(sys.executable),
        workspaces=WorkspaceManager(repo, work / "ws"),
        runs_dir=work / "runs",
        default_timeout_s=60,
    )


def run_execution(
    dataset: Dataset, cases: list[ExecutionCase], service: ExecutionService
) -> SuiteResult:
    def one(case: ExecutionCase) -> CaseResult:
        spec_args = dict(case.spec)
        spec_args["node_ids"] = tuple(spec_args.get("node_ids", ()))
        with start_run("eval_execution_case", input={"case": case.id}, tags=["eval"]) as handle:
            result = service.run_tests(RunSpec(**spec_args))  # becomes a span under this run
        output = {
            "status": result.status,
            "total": result.total,
            "passed": result.passed,
            "failed": result.failed,
            "errors": result.errors,
            "skipped": result.skipped,
        }
        return CaseResult(
            case.id, evaluate_execution(case.expected, result), output, run_id=handle.id
        )

    return run_cases("execution", dataset, cases, one)
