# Phase 4: Execution Layer

By the end of this phase, one call runs your Playwright + API framework in an isolated sandbox and returns structured results[cite: 5]:

```python
service.run_tests(RunSpec(target="ui", suite="smoke", env="qa"))
# RunResult(status="failed", 3 passed, 1 failed, failed test names, error text, artifacts)
```

In Phase 5 this becomes an MCP tool, and in Phase 6 the agent calls it[cite: 5].

```
RunSpec (validated allowlist, no free-form shell)
    │
    ▼
git worktree of target repo @ commit (clean checkout in .data/workspaces/<id>)
    │
    ▼
subprocess: <target venv python> -m pytest ... (argv list, scrubbed env, timeout, process group)
    │
    ▼
JUnit XML parsed into per-test results
    │
    ▼
copy reports/logs to .data/runs/<id>/ ──► remove worktree
    │
    ▼
RunResult + traced run + result.json
```

---

## 1. Design decisions: why this, why not the others

| Decision | Choice | Why | Why not the alternative |
| :--- | :--- | :--- | :--- |
| **Isolation** | `git worktree` per run[cite: 5] | Clean checkout of an exact commit in ~1 second[cite: 5]. Shares object store (no re-clone)[cite: 5]. Same mechanism Phase 7 uses to let agents edit code[cite: 5]. | **Working copy**: dirty files pollute results[cite: 5].<br>**Full clone**: slower, wastes disk[cite: 5].<br>**Docker per run**: strongest isolation, but requires Docker/image management (can sit behind same interface later)[cite: 5]. |
| **Process model** | Subprocess using target repo's own venv Python[cite: 5] | Framework needs its own deps (Playwright, Allure)[cite: 5]. Crashes/hangs won't take down platform[cite: 5]. Timeouts kill process groups[cite: 5]. | **In-process pytest import**: dependency clashes, no timeouts, one bad test kills agent[cite: 5]. |
| **Result parsing** | JUnit XML, not stdout[cite: 5] | Stable, machine-readable format[cite: 5]. | **Regex on stdout**: fragile; breaks when plugins or flags change[cite: 5]. |
| **XML parser** | `defusedxml`[cite: 5] | XML produced by code agent can edit; must treat as untrusted against entity-expansion bombs[cite: 5]. | **Plain `xml.etree`**: vulnerable to XML bomb attacks[cite: 5]. |
| **Inputs** | Typed `RunSpec` + allowlist validation[cite: 5] | Agent output is untrusted[cite: 5]. Suites, browsers, and envs come from fixed sets; keywords and test IDs are pattern-checked[cite: 5]. | **Free-form command string**: becomes a remote shell vulnerability[cite: 5]. |
| **Command execution**| `argv` list, never `shell=True`[cite: 5] | Prevents shell injection and quoting bugs[cite: 5]. | **Shell strings**: prone to command injection[cite: 5]. |
| **Environment** | Allowlist (`PATH`, `HOME`, ...) + target `.env` + named passthrough[cite: 5] | Platform secrets must never reach code the agent can edit[cite: 5]. | **Inheriting full environment**: leaks platform API keys[cite: 5]. |
| **Output** | Stream to files, keep tails in memory[cite: 5] | Prevents pipe deadlocks; full logs stay on disk for debugging[cite: 5]. | **`capture_output=True`**: buffers huge outputs in RAM[cite: 5]. |
| **Timeouts** | Wall-clock timeout kills process group[cite: 5] | Playwright spawns child browser processes; killing parent leaves orphans[cite: 5]. | **`proc.kill()` alone**: leaves orphan browser processes[cite: 5]. |
| **Repo state** | Runs committed code (commit SHA); warns if repo is dirty[cite: 5] | Reproducible: results are strictly tied to commit SHAs[cite: 5]. | **Silently running uncommitted code**: untraceable execution[cite: 5]. |

> **Threat model (stated honestly):** This protects against accidents so a bad test run can't wreck your working copy or leak secrets[cite: 5]. It is not a security sandbox against hostile code[cite: 5]. Worktrees share the `.git` directory and run as your user[cite: 5]. Untrusted code requires containers[cite: 5].

---

## 2. Setup

```bash
source .venv/bin/activate
mkdir -p src/qa_platform/execution
```

### Update `pyproject.toml`

Add to `dependencies`:

```toml
  "python-dotenv>=1.0",
  "defusedxml>=0.7",
```

```bash
pip install -e ".[dev]"
```

### Exception & Settings Updates

Append to `src/qa_platform/core/errors.py`:

```python
class ExecutionError(QAPlatformError):
    """A test run could not be set up or executed as requested."""
```

Update imports and add fields/validator to `src/qa_platform/core/settings.py`:

```python
from pydantic import SecretStr, field_validator

class Settings(BaseSettings):
    # ... existing fields ...
    target_python: Path | None = None       # the target repo's venv python
    target_ref: str = "HEAD"
    workspace_root: Path = Path(".data/workspaces")
    runs_dir: Path = Path(".data/runs")
    run_timeout_s: int = 900
    max_workers: int = 4
    runner_env_passthrough: str = ""        # comma-separated variable names
    keep_workspaces: bool = False           # keep worktrees for debugging
    artifact_max_mb: int = 200

    @field_validator("target_repo", "target_python", mode="before")
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value
```

### Environment Configuration (`.env`)

```bash
QAP_TARGET_REPO=/Users/gauravmahindra/Workspace/pythonProject/Playwright
QAP_TARGET_PYTHON=/Users/gauravmahindra/Workspace/pythonProject/Playwright/venv/bin/python
QAP_RUN_TIMEOUT_S=900
QAP_MAX_WORKERS=4
QAP_RUNNER_ENV_PASSTHROUGH=
QAP_KEEP_WORKSPACES=false
```

---

## 3. Implementation Code

### `src/qa_platform/execution/models.py`

```python
"""Data objects for test execution. Named RunSpec/CaseResult (not Test*) on purpose:
pytest tries to collect classes whose names start with 'Test'."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class RunSpec:
    """What to run. Every field is validated against an allowlist before use."""

    target: str = "ui"                 # ui | api | all
    suite: str = "smoke"               # smoke | regression | login | all
    env: str | None = None             # must match a config/environments/*.yaml name
    browser: str = "chromium"
    shots: str = "failure"
    common_cases: bool = False
    workers: int = 1                   # >1 uses pytest-xdist (-n)
    keyword: str | None = None         # pytest -k expression
    node_ids: tuple[str, ...] = ()     # exact tests, e.g. tests/ui/test_login.py::test_x
    ref: str | None = None             # git ref; default from settings
    timeout_s: int | None = None


@dataclass
class CaseResult:
    nodeid: str
    status: str                        # passed | failed | error | skipped
    duration_s: float
    message: str = ""                  # one-line reason
    detail: str = ""                   # tail of failure text


@dataclass
class RunResult:
    run_id: str
    status: str                        # passed | failed | no_tests | error | timeout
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
            total=self.total, passed=self.passed, failed=self.failed,
            errors=self.errors, skipped=self.skipped,
        )
        return data

    def brief(self) -> dict[str, Any]:
        """Small version stored on the traced run."""
        return {
            "run_id": self.run_id, "status": self.status, "total": self.total,
            "passed": self.passed, "failed": self.failed, "errors": self.errors,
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
```

### `src/qa_platform/execution/workspace.py`

```python
"""Git worktree sandboxes for running (and later editing) the target repo."""
from __future__ import annotations

import contextlib
import os
import re
import shutil
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

from qa_platform.core.errors import ExecutionError
from qa_platform.core.logging import get_logger
from qa_platform.storage.models import new_id

log = get_logger(__name__)

REF_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/~^@{}\-]{0,199}$")
BRANCH_PATTERN = re.compile(r"^qa-agent/[A-Za-z0-9._-]{1,80}$")

DEFAULT_WRITABLE = ("tests/*", "framework/*", "test_data/*")
DENIED_PARTS = frozenset({".git", ".github"})
DENIED_SUFFIXES = frozenset({".pem", ".key"})


def check_writable(rel_path: str, allow: tuple[str, ...] = DEFAULT_WRITABLE) -> str:
    """Returns the normalised path, or raises. Used before agent writes any file."""
    path = PurePosixPath(rel_path.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ExecutionError(f"Illegal path: {rel_path}")
    if DENIED_PARTS & set(path.parts) or path.name.startswith(".env"):
        raise ExecutionError(f"Writing to {rel_path} is not allowed")
    if path.suffix in DENIED_SUFFIXES:
        raise ExecutionError(f"Writing to {rel_path} is not allowed")
    if not any(fnmatchcase(path.as_posix(), pattern) for pattern in allow):
        raise ExecutionError(f"{rel_path} is outside the writable areas {list(allow)}")
    return path.as_posix()


@dataclass(frozen=True)
class Workspace:
    id: str
    path: Path
    ref: str
    commit: str
    branch: str | None = None

    def resolve(self, rel_path: str) -> Path:
        """Resolves path and refuses anything escaping the workspace."""
        root = self.path.resolve()
        target = (root / rel_path).resolve()
        if target != root and root not in target.parents:
            raise ExecutionError(f"Path escapes the workspace: {rel_path}")
        return target


class WorkspaceManager:
    def __init__(self, repo: Path, root: Path, keep: bool = False) -> None:
        self.repo = repo.resolve()
        self.root = root.resolve()
        self.keep = keep

    def _git(self, *args: str, cwd: Path | None = None) -> str:
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        try:
            proc = subprocess.run(
                ["git", *args], cwd=cwd or self.repo, env=env,
                capture_output=True, text=True, timeout=120,
            )
        except FileNotFoundError:
            raise ExecutionError("git is not installed or not on PATH") from None
        except subprocess.TimeoutExpired:
            raise ExecutionError(f"git {args[0]} timed out") from None
        if proc.returncode != 0:
            raise ExecutionError(f"git {args[0]} failed: {proc.stderr.strip()[:500]}")
        return proc.stdout.strip()

    def ensure_repo(self) -> None:
        if not self.repo.is_dir():
            raise ExecutionError(f"Target repo not found: {self.repo}")
        self._git("rev-parse", "--is-inside-work-tree")

    def is_dirty(self) -> bool:
        """True when uncommitted/untracked files exist."""
        return bool(self._git("status", "--porcelain"))

    def create(self, ref: str | None = None, branch: str | None = None) -> Workspace:
        ref = ref or "HEAD"
        if not REF_PATTERN.match(ref):
            raise ExecutionError(f"Invalid git ref: {ref!r}")
        commit = self._git("rev-parse", "--verify", f"{ref}^{{commit}}")
        ws_id = new_id()
        path = self.root / ws_id
        self.root.mkdir(parents=True, exist_ok=True)
        if branch:
            if not BRANCH_PATTERN.match(branch):
                raise ExecutionError(f"Branch must look like qa-agent/<name>, got {branch!r}")
            self._git("worktree", "add", "-b", branch, str(path), commit)
        else:
            self._git("worktree", "add", "--detach", str(path), commit)
        return Workspace(ws_id, path, ref, commit, branch)

    def remove(self, ws: Workspace, delete_branch: bool = False) -> None:
        try:
            self._git("worktree", "remove", "--force", str(ws.path))
        except ExecutionError:
            shutil.rmtree(ws.path, ignore_errors=True)
            with contextlib.suppress(ExecutionError):
                self._git("worktree", "prune")
        if delete_branch and ws.branch:
            with contextlib.suppress(ExecutionError):
                self._git("branch", "-D", ws.branch)

    @contextmanager
    def temporary(self, ref: str | None = None) -> Iterator[Workspace]:
        ws = self.create(ref)
        try:
            yield ws
        finally:
            if self.keep:
                log.info("workspace_kept", path=str(ws.path))
            else:
                self.remove(ws)

    def cleanup_stale(self, max_age_hours: float = 24.0) -> list[str]:
        """Removes worktrees left behind by crashed runs."""
        removed: list[str] = []
        if not self.root.is_dir():
            return removed
        cutoff = time.time() - max_age_hours * 3600
        for child in self.root.iterdir():
            if child.is_dir() and child.stat().st_mtime < cutoff:
                shutil.rmtree(child, ignore_errors=True)
                removed.append(child.name)
        if removed:
            with contextlib.suppress(ExecutionError):
                self._git("worktree", "prune")
        return removed
```

### `src/qa_platform/execution/spec.py`

```python
"""Turns a RunSpec into a safe command line and a scrubbed environment."""
from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

from dotenv import dotenv_values

from qa_platform.core.errors import ExecutionError
from qa_platform.execution.models import RunSpec
from qa_platform.execution.workspace import REF_PATTERN

TARGET_PATHS = {"ui": ["tests/ui"], "api": ["tests/api"], "all": []}
SUITES = ("smoke", "regression", "login", "all")
BROWSERS = ("chromium", "firefox", "webkit")
SHOTS = ("off", "failure", "success", "all")

_ENV_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,30}$")
_KEYWORD = re.compile(r"^[A-Za-z0-9_(][A-Za-z0-9_\[\]\-\. ()]{0,119}$")
_NODE_ID = re.compile(r"^tests/[A-Za-z0-9_./-]+\.py(::[A-Za-z0-9_\[\]\-\.]+)*$")

BASE_ENV_KEYS = (
    "PATH", "HOME", "USER", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TEMP", "TMP",
    "TERM", "SYSTEMROOT", "USERPROFILE", "XDG_CACHE_HOME", "PLAYWRIGHT_BROWSERS_PATH",
)


def validate_spec(spec: RunSpec, available_envs: list[str] | None, max_workers: int) -> None:
    problems: list[str] = []
    if spec.target not in TARGET_PATHS:
        problems.append(f"target must be one of {sorted(TARGET_PATHS)}")
    if spec.suite not in SUITES:
        problems.append(f"suite must be one of {list(SUITES)}")
    if spec.browser not in BROWSERS:
        problems.append(f"browser must be one of {list(BROWSERS)}")
    if spec.shots not in SHOTS:
        problems.append(f"shots must be one of {list(SHOTS)}")
    if not isinstance(spec.workers, int) or not 1 <= spec.workers <= max_workers:
        problems.append(f"workers must be between 1 and {max_workers}")
    if spec.timeout_s is not None and not 1 <= spec.timeout_s <= 3600:
        problems.append("timeout_s must be between 1 and 3600")
    if spec.env is not None:
        if not _ENV_NAME.match(spec.env):
            problems.append(f"invalid env name {spec.env!r}")
        elif available_envs is not None and spec.env not in available_envs:
            problems.append(f"env '{spec.env}' is not available. Choose from {available_envs}")
    if spec.keyword is not None and not _KEYWORD.match(spec.keyword):
        problems.append(f"invalid keyword expression {spec.keyword!r}")
    for node_id in spec.node_ids:
        file_part = node_id.split("::", 1)[0]
        if not _NODE_ID.match(node_id) or ".." in file_part.split("/"):
            problems.append(f"invalid node id {node_id!r}")
    if spec.ref is not None and not REF_PATTERN.match(spec.ref):
        problems.append(f"invalid ref {spec.ref!r}")
    if problems:
        raise ExecutionError("Invalid run request: " + "; ".join(problems))


def build_command(spec: RunSpec, python: Path, junit_path: Path) -> list[str]:
    cmd = [
        str(python), "-m", "pytest", "-p", "no:cacheprovider", "--color=no",
        "-o", "junit_family=xunit2", f"--junitxml={junit_path}",
    ]
    if spec.suite != "all":
        cmd += ["-m", spec.suite]
    if spec.env:
        cmd += ["--env", spec.env]
    if spec.target in ("ui", "all"):
        cmd += ["--browser", spec.browser, "--shots", spec.shots]
    if spec.common_cases:
        cmd += ["--common-cases", "true"]
    if spec.workers > 1:
        cmd += ["-n", str(spec.workers)]
    if spec.keyword:
        cmd += ["-k", spec.keyword]
    cmd += list(spec.node_ids) or TARGET_PATHS[spec.target]
    return cmd


def build_env(
    repo: Path,
    python: Path,
    passthrough: Iterable[str] = (),
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """An allowlisted environment: platform secrets never reach tests."""
    source = os.environ if environ is None else environ
    env = {key: source[key] for key in BASE_ENV_KEYS if key in source}
    dotenv = repo / ".env"
    if dotenv.is_file():
        env.update({k: v for k, v in dotenv_values(dotenv).items() if v is not None})
    env.update({name: source[name] for name in passthrough if name in source})
    env["PATH"] = os.pathsep.join(p for p in (str(python.parent), env.get("PATH", "")) if p)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env
```

### `src/qa_platform/execution/process.py`

```python
"""Runs a command with a timeout and kills the whole process group on expiry."""
from __future__ import annotations

import contextlib
import os
import signal
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path


def _kill_tree(proc: subprocess.Popen[bytes]) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        if hasattr(os, "killpg"):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        else:
            proc.kill()


def run_process(
    cmd: Sequence[str],
    cwd: Path,
    env: Mapping[str, str],
    timeout_s: float,
    stdout_path: Path,
    stderr_path: Path,
) -> tuple[int | None, bool]:
    """Returns (exit_code, timed_out). Output streams to files."""
    with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
        proc = subprocess.Popen(
            list(cmd), cwd=cwd, env=dict(env), stdout=out, stderr=err,
            stdin=subprocess.DEVNULL, start_new_session=True,
        )
        try:
            return proc.wait(timeout=timeout_s), False
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            proc.wait()
            return None, True
        except BaseException:
            _kill_tree(proc)
            raise


def tail(path: Path, max_chars: int) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        fh.seek(max(0, size - max_chars * 4))
        data = fh.read()
    return data.decode("utf-8", errors="replace")[-max_chars:]
```

### `src/qa_platform/execution/results.py`

```python
"""JUnit XML -> structured results."""
from __future__ import annotations

from pathlib import Path

from defusedxml import ElementTree as ET

from qa_platform.execution.models import CaseResult

DETAIL_CHARS = 1500
_STATUS = {"failure": "failed", "error": "error", "skipped": "skipped"}


def nodeid_from(classname: str, name: str) -> str:
    if not classname:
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
    except (ET.ParseError, ValueError):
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
    if timed_out:
        return "timeout"
    return {0: "passed", 1: "failed", 5: "no_tests"}.get(exit_code, "error")  # type: ignore[arg-type]
```

### `src/qa_platform/execution/service.py`

```python
"""ExecutionService: validate -> sandbox -> run -> parse -> persist."""
from __future__ import annotations

import json
import re
import shutil
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from qa_platform.core.errors import ExecutionError
from qa_platform.core.logging import get_logger
from qa_platform.execution.models import RunResult, RunSpec
from qa_platform.execution.process import run_process, tail
from qa_platform.execution.results import derive_status, parse_junit
from qa_platform.execution.spec import build_command, build_env, validate_spec
from qa_platform.execution.workspace import WorkspaceManager
from qa_platform.observability.tracer import current_run_id, span, start_run
from qa_platform.storage.models import new_id

log = get_logger(__name__)
DIRTY_NOTE = "Repo has uncommitted changes. The sandbox runs committed code only."
ARTIFACT_DIRS = ("reports", "logs")


@contextmanager
def _traced(payload: dict[str, Any]) -> Iterator[tuple[str, Any]]:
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

    def run_tests(self, spec: RunSpec) -> RunResult:
        validate_spec(spec, self._available_envs(), self.max_workers)
        timeout_s = spec.timeout_s or self.default_timeout_s
        payload = {k: v for k, v in vars(spec).items() if v not in (None, (), False)}
        with _traced(payload) as (exec_id, handle):
            result = self._execute(exec_id, spec, timeout_s)
            handle.set_output(result.brief())
        return result

    def get_result(self, run_id: str) -> dict[str, Any] | None:
        if not re.fullmatch(r"[a-f0-9]{32}", run_id):
            raise ExecutionError("Invalid run id")
        path = self.runs_dir / run_id / "result.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def _execute(self, exec_id: str, spec: RunSpec, timeout_s: int) -> RunResult:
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
            log.info("run_tests_start", exec_id=exec_id, commit=ws.commit[:8], cmd=command[3:])
            exit_code, timed_out = run_process(
                command, ws.path, env, timeout_s, out_log, err_log
            )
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
            run_id=exec_id, status=status, exit_code=exit_code, duration_s=round(duration, 2),
            commit=commit, ref=ref, command=command, cases=cases, artifacts_dir=artifacts,
            stdout_tail=stdout_tail, stderr_tail=stderr_tail,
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
            shutil.copytree(src, dest / name, symlinks=True)
            copied = True
        return str(dest) if copied else None
```

### `src/qa_platform/execution/factory.py`

```python
"""Builds the settings-driven ExecutionService once per process."""
from __future__ import annotations

from functools import lru_cache

from qa_platform.core.errors import ConfigurationError
from qa_platform.core.settings import get_settings
from qa_platform.execution.service import ExecutionService
from qa_platform.execution.workspace import WorkspaceManager


@lru_cache(maxsize=1)
def get_execution_service() -> ExecutionService:
    s = get_settings()
    if not s.target_repo:
        raise ConfigurationError("QAP_TARGET_REPO is not set (path to your automation repo).")
    if not s.target_python:
        raise ConfigurationError("QAP_TARGET_PYTHON is not set (the repo's venv python).")
    repo = s.target_repo.expanduser().resolve()
    python = s.target_python.expanduser().absolute()
    if not python.exists():
        raise ConfigurationError(f"QAP_TARGET_PYTHON does not exist: {python}")
    names = [n.strip() for n in s.runner_env_passthrough.split(",") if n.strip()]
    return ExecutionService(
        repo=repo,
        python=python,
        workspaces=WorkspaceManager(repo, s.workspace_root, keep=s.keep_workspaces),
        runs_dir=s.runs_dir.resolve(),
        default_ref=s.target_ref,
        default_timeout_s=s.run_timeout_s,
        max_workers=s.max_workers,
        passthrough=names,
        artifact_max_mb=s.artifact_max_mb,
    )


def reset_execution_caches() -> None:
    get_execution_service.cache_clear()
```

---

## 4. CLI Additions (`src/qa_platform/cli.py`)

Add imports:

```python
import json
import subprocess

from qa_platform.execution.factory import get_execution_service
from qa_platform.execution.models import RunSpec
from qa_platform.execution.spec import BROWSERS, SHOTS, SUITES
```

Add functions:

```python
def _check_target() -> list[str]:
    if not get_settings().target_repo:
        return ["QAP_TARGET_REPO is not set (needed from Phase 4)"]
    try:
        service = get_execution_service()
        service.workspaces.ensure_repo()
    except QAPlatformError as exc:
        return [str(exc)]
    probe = subprocess.run(
        [str(service.python), "-c", "import pytest, playwright"],
        capture_output=True, text=True, timeout=60,
    )
    if probe.returncode != 0:
        return [f"Target python cannot import pytest/playwright: {probe.stderr.strip()[-200:]}"]
    print(f"target   : {service.repo} (python: {service.python})")
    return []


def cmd_run_tests(args: argparse.Namespace) -> int:
    spec = RunSpec(
        target=args.target, suite=args.suite, env=args.env, browser=args.browser,
        shots=args.shots, common_cases=args.common_cases, workers=args.workers,
        keyword=args.keyword, ref=args.ref,
    )
    result = get_execution_service().run_tests(spec)
    print(result.summary())
    print(f"\nrun_id={result.run_id}")
    print(f"files : .data/runs/{result.run_id}/  (result.json, junit.xml, logs, artifacts)")
    return 0 if result.status == "passed" else 1


def cmd_results(run_id: str) -> int:
    data = get_execution_service().get_result(run_id)
    if data is None:
        print(f"No result for run id {run_id}")
        return 1
    print(json.dumps(data, indent=2)[:6000])
    return 0
```

Inside `doctor()`, append:

```python
    problems += _check_target()
```

Add subparsers to `main()`:

```python
    rt = sub.add_parser("run-tests", help="run target repo's tests in a sandbox")
    rt.add_argument("--target", choices=["ui", "api", "all"], default="ui")
    rt.add_argument("--suite", choices=SUITES, default="smoke")
    rt.add_argument("--env", default=None)
    rt.add_argument("--browser", choices=BROWSERS, default="chromium")
    rt.add_argument("--shots", choices=SHOTS, default="failure")
    rt.add_argument("--common-cases", action="store_true")
    rt.add_argument("--workers", type=int, default=1)
    rt.add_argument("--keyword", default=None)
    rt.add_argument("--ref", default=None)
    res = sub.add_parser("results")
    res.add_argument("run_id")
```

Add dispatch handlers in `main()`:

```python
        if args.command == "run-tests":
            return cmd_run_tests(args)
        if args.command == "results":
            return cmd_results(args.run_id)
```

Append `Makefile` target:

```makefile
.PHONY: run-smoke
run-smoke:
	python -m qa_platform.cli run-tests --target ui --suite smoke
```

---

## 5. Unit Tests

### `tests/conftest.py` Additions

```python
import subprocess
import sys
from pathlib import Path

from qa_platform.execution.service import ExecutionService
from qa_platform.execution.workspace import WorkspaceManager

FAKE_CONFTEST = """\
def pytest_addoption(parser):
    parser.addoption("--env", default=None)
    parser.addoption("--browser", action="append", default=[])
    parser.addoption("--shots", default="failure")
    parser.addoption("--common-cases", default=None)
"""

FAKE_FILES = {
    ".gitignore": ".env\nreports/\n",
    "pytest.ini": "[pytest]\nmarkers =\n    smoke: s\n    regression: r\n"
    "    login: l\n    api: a\n",
    "conftest.py": FAKE_CONFTEST,
    "config/environments/qa.yaml": "name: qa\n",
    "config/environments/dev.yaml": "name: dev\n",
    "tests/ui/test_login.py": (
        "from pathlib import Path\n\nimport pytest\n\n\n"
        "@pytest.mark.smoke\ndef test_valid_login():\n"
        "    Path('reports').mkdir(exist_ok=True)\n"
        "    Path('reports/hello.txt').write_text('hi')\n\n\n"
        "@pytest.mark.regression\ndef test_always_fails():\n"
        "    assert 1 == 2, 'expected 1 but was 2'\n\n\n"
        "class TestGroup:\n"
        "    @pytest.mark.smoke\n"
        "    @pytest.mark.parametrize('n', [1, 2])\n"
        "    def test_param(self, n):\n"
        "        assert n > 0\n"
    ),
    "tests/ui/test_envcheck.py": (
        "import os\n\nimport pytest\n\n\n@pytest.mark.regression\n"
        "def test_environment_is_scrubbed():\n"
        "    assert 'QAP_API_KEY' not in os.environ\n"
        "    assert 'OPENAI_API_KEY' not in os.environ\n"
        "    assert os.environ.get('FROM_DOTENV') == 'yes'\n"
        "    assert os.environ.get('PASSED_THROUGH') == '1'\n"
    ),
    "tests/ui/test_slow.py": (
        "import time\n\nimport pytest\n\n\n@pytest.mark.login\n"
        "def test_slow():\n    time.sleep(60)\n"
    ),
    "tests/api/test_api.py": (
        "import pytest\n\npytestmark = pytest.mark.api\n\n\n"
        "@pytest.mark.smoke\ndef test_api_ok():\n    pass\n"
    ),
}


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo, check=True, capture_output=True,
    )


@pytest.fixture
def target_repo(tmp_path):
    repo = tmp_path / "target"
    for rel, text in FAKE_FILES.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    (repo / ".env").write_text("FROM_DOTENV=yes\n")
    return repo


@pytest.fixture
def exec_service(target_repo, tmp_path, db, monkeypatch):
    monkeypatch.setenv("QAP_API_KEY", "should-not-leak")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("PASSED_THROUGH", "1")
    return ExecutionService(
        repo=target_repo,
        python=Path(sys.executable),
        workspaces=WorkspaceManager(target_repo, tmp_path / "ws"),
        runs_dir=tmp_path / "runs",
        default_timeout_s=120,
        passthrough=("PASSED_THROUGH",),
    )
```

### `tests/unit/test_execution_spec.py`

```python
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
    assert ["-m", "smoke"] == cmd[cmd.index("-m") : cmd.index("-m") + 2]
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
        tmp_path, Path("/venv/bin/python"), ["KEEP"],
        {"PATH": "/usr/bin", "HOME": "/h", "SECRET_KEY": "x", "KEEP": "y"},
    )
    assert env["FROM_FILE"] == "1" and env["KEEP"] == "y" and env["HOME"] == "/h"
    assert "SECRET_KEY" not in env
    assert env["PATH"].startswith("/venv/bin")
```

### `tests/unit/test_execution_results.py`

```python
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


@pytest.mark.parametrize(
    ("code", "timed_out", "expected"),
    [(0, False, "passed"), (1, False, "failed"), (5, False, "no_tests"),
     (2, False, "error"), (4, False, "error"), (None, True, "timeout")],
)
def test_exit_codes_map_to_statuses(code, timed_out, expected):
    assert derive_status(code, timed_out) == expected
```

### `tests/unit/test_execution_workspace.py`

```python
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
    assert not (ws.path / ".env").exists()
    mgr.remove(ws)
    assert not ws.path.exists()


def test_temporary_cleans_up_even_on_error(mgr):
    with pytest.raises(RuntimeError), mgr.temporary() as ws:
        raise RuntimeError("boom")
    assert not ws.path.exists()


@pytest.mark.parametrize("ref", ["--upload-pack=evil", "-x", "no spaces", ""])
def test_dangerous_refs_are_rejected(mgr, ref):
    if ref == "":
        ref = "!"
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


@pytest.mark.parametrize("path", ["tests/ui/test_x.py", "framework/pages/p.py",
                                  "test_data/api/x/cases.json"])
def test_writable_paths(path):
    assert check_writable(path) == path


@pytest.mark.parametrize("path", [".github/workflows/ci.yml", ".env", "tests/.env.local",
                                  "../x.py", "/etc/passwd", "conftest.py", "config/qa.yaml",
                                  "tests/key.pem", ".git/config"])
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
```

### `tests/unit/test_execution_service.py`

```python
import shutil
from pathlib import Path

import pytest

from qa_platform.core.errors import ExecutionError
from qa_platform.execution.models import RunSpec
from qa_platform.storage import repository as repo

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(shutil.which("git") is None, reason="git not installed"),
]


def test_smoke_run_passes_and_collects_artifacts(exec_service):
    result = exec_service.run_tests(RunSpec(target="ui", suite="smoke", env="qa"))
    assert result.status == "passed"
    assert (result.total, result.passed) == (3, 3)
    assert "tests/ui/test_login.py::TestGroup::test_param[1]" in [c.nodeid for c in result.cases]
    assert (Path(result.artifacts_dir) / "reports" / "hello.txt").read_text() == "hi"
    assert not any(exec_service.workspaces.root.iterdir())


def test_failures_carry_names_and_assertion_text(exec_service):
    result = exec_service.run_tests(RunSpec(target="ui", suite="regression"))
    assert result.status == "failed"
    assert (result.passed, result.failed) == (1, 1)
    bad = next(c for c in result.cases if c.status == "failed")
    assert bad.nodeid == "tests/ui/test_login.py::test_always_fails"
    assert "expected 1 but was 2" in bad.detail
    assert "FAILED tests/ui/test_login.py::test_always_fails" in result.summary()


def test_environment_is_scrubbed_but_dotenv_and_passthrough_arrive(exec_service):
    result = exec_service.run_tests(RunSpec(target="ui", suite="regression", keyword="scrubbed"))
    assert result.status == "passed", result.summary()


def test_api_target_runs_only_api_tests(exec_service):
    result = exec_service.run_tests(RunSpec(target="api", suite="smoke"))
    assert [c.nodeid for c in result.cases] == ["tests/api/test_api.py::test_api_ok"]


def test_empty_selection_is_no_tests_not_an_error(exec_service):
    result = exec_service.run_tests(RunSpec(target="api", suite="login"))
    assert result.status == "no_tests"
    assert "No tests matched" in result.note


def test_timeout_kills_the_run(exec_service):
    result = exec_service.run_tests(RunSpec(target="ui", suite="login", timeout_s=3))
    assert result.status == "timeout"
    assert result.duration_s < 30
    assert "Timed out" in result.note


def test_node_ids_select_exact_tests(exec_service):
    spec = RunSpec(node_ids=("tests/ui/test_login.py::test_valid_login",), suite="all")
    result = exec_service.run_tests(spec)
    assert (result.status, result.total) == ("passed", 1)


def test_unknown_env_is_rejected_before_anything_runs(exec_service):
    with pytest.raises(ExecutionError, match="not available"):
        exec_service.run_tests(RunSpec(env="prod"))
    assert not exec_service.runs_dir.exists()


def test_pytest_usage_errors_become_error_status(exec_service):
    result = exec_service.run_tests(RunSpec(node_ids=("tests/ui/missing_file.py",), suite="all"))
    assert result.status == "error"
    assert result.note


def test_dirty_repo_is_flagged(exec_service, target_repo):
    (target_repo / "tests/ui/test_unsaved.py").write_text("x = 1\n")
    result = exec_service.run_tests(RunSpec(suite="smoke"))
    assert "uncommitted" in result.note


def test_run_is_traced_and_result_is_retrievable(exec_service):
    result = exec_service.run_tests(RunSpec(suite="smoke"))
    record = repo.find_run(result.run_id)
    assert record.kind == "test_execution"
    assert record.output["status"] == "passed"
    assert exec_service.get_result(result.run_id)["total"] == 3
    with pytest.raises(ExecutionError):
        exec_service.get_result("../../etc/passwd")
```

---

## 6. Verification & CLI Test

```bash
ruff check src tests --fix && ruff format src tests
pytest -m unit               # Runs offline tests against temporary target repos
```

Test against real automation framework:

```bash
python -m qa_platform.cli doctor
python -m qa_platform.cli run-tests --target ui --suite smoke --env qa
python -m qa_platform.cli run-tests --target api --suite smoke
python -m qa_platform.cli run-tests --target ui --suite regression --workers 3
```

Checkpoint commit:

```bash
make lint && make test
git add . && git commit -m "Phase 4: sandboxed test execution layer"
```

---

## 6. Interview Notes for Phase 4

* **"How does your agent run tests safely?"**  
  Through a typed `RunSpec` validated against allowlists, never free-form commands[cite: 5]. The run happens in a throwaway git worktree pinned to a commit, in a subprocess with an allowlisted environment, a hard timeout that kills the process group, and no shell[cite: 5].

* **"Why subprocess and not import pytest?"**  
  The framework has its own dependencies and venv, a hang or crash can't take the agent down, and a timeout needs a process boundary[cite: 5].

* **"Why JUnit XML?"**  
  It is a stable machine format that every CI tool understands[cite: 5]. Console parsing breaks when plugins or flags change[cite: 5]. I parse it with `defusedxml` because the code that produces it is untrusted[cite: 5].

* **"How do you handle secrets?"**  
  The platform's environment is never inherited[cite: 5]. The sandbox gets a base allowlist, the target repo's own `.env`, and explicitly named passthrough variables[cite: 5]. Traces are redacted at the storage boundary (Phase 2)[cite: 5].

* **"What is prompt injection's blast radius here?"**  
  An injected instruction can at most pick a valid `RunSpec`[cite: 5]. There is no shell, no arbitrary paths and no arbitrary refs[cite: 5]. Phase 7 adds the path allowlist (`check_writable`) so edits are confined to `tests/`, `framework/` and `test_data/`, and `.github/`, `.env` and keys are denied[cite: 5].

* **"Why exit codes and statuses instead of pass/fail?"**  
  The agent needs to tell apart "tests failed" (a product signal), "no tests matched" (a bad request), "error" (the run itself is broken) and "timeout"[cite: 5]. Each needs a different reaction, and this is what tool-error handling in Phase 6 builds on[cite: 5].

* **"Why does it warn on uncommitted changes?"**  
  Reproducibility[cite: 5]. A result is tied to a commit SHA, so it can be compared across runs and by the evaluation layer[cite: 5].

* **"How would you scale or harden this?"**  
  Replace the subprocess runner with a container executor (same `run_process` contract), run on a job queue with per-run CPU and memory limits, add a concurrency cap, and send artifacts to object storage instead of disk[cite: 5].

## 7. Known Limits

* **Accident Protection Scope:** It protects against accidents, not malicious code (shared `.git`, same OS user)[cite: 5]. Containers are the next level[cite: 5].
* **Platform Support:** macOS and Linux are the tested platforms[cite: 5]. Process-group killing falls back to `kill()` elsewhere[cite: 5].
* **JUnit Heuristic:** Node IDs are rebuilt from JUnit class names by a heuristic (the last `test_*` segment is the module)[cite: 5]. It is correct for normal layouts and covered by tests[cite: 5].
* **No Concurrency Limit:** No concurrency limit: two simultaneous runs are allowed and isolated, but nothing caps how many[cite: 5]. Add a semaphore at the API layer[cite: 5].
* **Reporting Scope:** Allure and HTML reports are copied as artifacts but not merged or summarised yet[cite: 5]. That is Phase 10 reporting[cite: 5].

---

## Your Tasks

1. **Verification:** Apply everything and get `make lint && make test` green[cite: 5].
2. **Framework Experiments:** Run the five experiments above on your real framework[cite: 5].
3. **Flaky & Slow Test Identification:** Write down which of your real tests are slow or flaky[cite: 5]. The agent will need that knowledge for deciding what to run[cite: 5].