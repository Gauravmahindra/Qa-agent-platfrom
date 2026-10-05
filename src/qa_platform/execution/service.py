"""ExecutionService: validate -> sandbox -> run -> parse -> persist."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from qa_platform.core.errors import ExecutionError
from qa_platform.core.logging import get_logger
from qa_platform.execution.models import RunResult, RunSpec
from qa_platform.execution.process import run_process, tail
from qa_platform.execution.results import derive_status, error_excerpt, parse_junit
from qa_platform.execution.spec import (
    build_collect_command,
    build_command,
    build_env,
    validate_spec,
)
from qa_platform.execution.workspace import WorkspaceManager, write_files
from qa_platform.observability.tracer import current_run_id, span, start_run
from qa_platform.storage.models import new_id

log = get_logger(__name__)
DIRTY_NOTE = "Repo has uncommitted changes. The sandbox runs committed code only."
ARTIFACT_DIRS = ("reports", "logs")
_NODEID_LINE = re.compile(r"^tests/[^\s]*\.py::.+$")


@contextmanager
def _traced(payload: dict[str, Any]) -> Iterator[tuple[str, Any]]:
    """Own traced run when called directly, a tool span when called by an agent."""
    if current_run_id() is None:
        with start_run("test_execution", input=payload, tags=["execution"]) as run:
            yield run.id, run
    else:
        with span("tool", "run_tests", input=payload) as sp:
            yield new_id(), sp


class ExecutionService:
    def __init__(
        self,
        repo: Path,
        python: Path,
        workspaces: WorkspaceManager,
        runs_dir: Path,
        default_ref: str = "HEAD",
        default_timeout_s: int = 900,
        max_workers: int = 4,
        passthrough: Iterable[str] = (),
        artifact_max_mb: int = 200,
    ) -> None:
        self.repo = repo
        self.python = python
        self.workspaces = workspaces
        self.runs_dir = runs_dir
        self.default_ref = default_ref
        self.default_timeout_s = default_timeout_s
        self.max_workers = max_workers
        self.passthrough = tuple(passthrough)
        self.artifact_max_mb = artifact_max_mb

    def _available_envs(self) -> list[str] | None:
        env_dir = self.repo / "config" / "environments"
        return sorted(p.stem for p in env_dir.glob("*.yaml")) if env_dir.is_dir() else None

    def run_tests(self, spec: RunSpec, overlay: dict[str, str] | None = None) -> RunResult:
        validate_spec(spec, self._available_envs(), self.max_workers)
        timeout_s = spec.timeout_s or self.default_timeout_s
        payload = {k: v for k, v in vars(spec).items() if v not in (None, (), False)}
        if overlay:
            payload["overlay_files"] = len(overlay)
        with _traced(payload) as (exec_id, handle):
            result = self._execute(exec_id, spec, timeout_s, overlay)
            handle.set_output(result.brief())
        return result

    def get_result(self, run_id: str) -> dict[str, Any] | None:
        if not re.fullmatch(r"[a-f0-9]{32}", run_id):
            raise ExecutionError("Invalid run id")
        path = self.runs_dir / run_id / "result.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    # ------------------------------------------------------------------ internals
    def _execute(
        self, exec_id: str, spec: RunSpec, timeout_s: int, overlay: dict[str, str] | None = None
    ) -> RunResult:
        run_dir = self.runs_dir / exec_id
        run_dir.mkdir(parents=True, exist_ok=True)
        out_log, err_log = run_dir / "stdout.log", run_dir / "stderr.log"
        junit = run_dir / "junit.xml"
        command = build_command(spec, self.python, junit)
        env = build_env(self.repo, self.python, self.passthrough)
        notes = [DIRTY_NOTE] if self.workspaces.is_dirty() else []

        started = time.perf_counter()
        ref = spec.ref or self.default_ref
        with self.workspaces.temporary(ref) as ws:
            if overlay:
                write_files(ws, overlay)  # re-validated: same allowlist as apply
            log.info("run_tests_start", exec_id=exec_id, commit=ws.commit[:8], cmd=command[3:])
            exit_code, timed_out = run_process(command, ws.path, env, timeout_s, out_log, err_log)
            artifacts = self._copy_artifacts(ws.path, run_dir / "artifacts")
            commit = ws.commit
        duration = time.perf_counter() - started

        cases = parse_junit(junit)
        status = derive_status(exit_code, timed_out)
        stdout_tail, stderr_tail = tail(out_log, 3000), tail(err_log, 1500)
        if timed_out:
            notes.append(f"Timed out after {timeout_s}s. The process group was killed.")
        elif status == "error":
            reason = stderr_tail.strip() or stdout_tail.strip()
            notes.append(f"pytest could not complete: {reason[-400:]}")
        elif status == "no_tests":
            notes.append("No tests matched this target/suite/keyword combination.")

        result = RunResult(
            run_id=exec_id,
            status=status,
            exit_code=exit_code,
            duration_s=round(duration, 2),
            commit=commit,
            ref=ref,
            command=command,
            cases=cases,
            artifacts_dir=artifacts,
            stdout_tail=stdout_tail,
            stderr_tail=stderr_tail,
            note=" | ".join(notes) or None,
        )
        (run_dir / "result.json").write_text(
            json.dumps(result.to_dict(), indent=2), encoding="utf-8"
        )
        log.info("run_tests_done", exec_id=exec_id, status=status, total=result.total)
        return result

    def _copy_artifacts(self, ws_path: Path, dest: Path) -> str | None:
        copied = False
        for name in ARTIFACT_DIRS:
            src = ws_path / name
            if not src.is_dir():
                continue
            size = sum(
                f.stat().st_size for f in src.rglob("*") if f.is_file() and not f.is_symlink()
            )
            if size > self.artifact_max_mb * 1024 * 1024:
                log.warning("artifacts_skipped_too_large", dir=name, mb=size // 1_048_576)
                continue
            shutil.copytree(src, dest / name, symlinks=True)  # links stay links
            copied = True
        return str(dest) if copied else None

    def list_tests(self, spec: RunSpec) -> list[str]:
        """Collects test ids in a clean checkout, without running anything."""
        validate_spec(spec, self._available_envs(), self.max_workers)
        command = build_collect_command(spec, self.python)
        env = build_env(self.repo, self.python, self.passthrough)
        with tempfile.TemporaryDirectory() as tmp:
            out, err = Path(tmp) / "out.log", Path(tmp) / "err.log"
            with self.workspaces.temporary(spec.ref or self.default_ref) as ws:
                code, timed_out = run_process(command, ws.path, env, 120, out, err)
            text = out.read_text(encoding="utf-8", errors="replace")
            stderr = tail(err, 800)
        if timed_out:
            raise ExecutionError("Collecting tests timed out after 120s")
        if code not in (0, 5):  # 5 = nothing matched: a valid, empty answer
            raise ExecutionError(f"Collecting tests failed: {error_excerpt(text) or stderr}")
        ids = [ln.strip() for ln in text.splitlines() if _NODEID_LINE.match(ln.strip())]
        return list(dict.fromkeys(ids))  # de-duplicate, keep order
