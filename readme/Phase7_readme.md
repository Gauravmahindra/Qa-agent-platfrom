# Phase 7: Skills and Controlled Changes

By the end of this phase you can type:

```bash
python -m qa_platform.cli agent --skill generate_tests "Write an automated test for TC-LOGIN-005"
```

The agent reads the requirement, studies your existing page objects, drafts a test, and runs it in a sandbox with its files applied[cite: 8]. It then shows you the diff and the validation result[cite: 8]. Only after you approve does it create a branch with a commit in your Playwright repo[cite: 8]. It never pushes, never merges, and never touches your working copy[cite: 8].

```
search_knowledge  browse_repo  draft_change  proposal (diff + validation, stored OUTSIDE your repo)
                                                        │
                       human sees the diff  apply_change (write risk, approval gate)
                                                        │
                                                        ▼
                                  new branch qa-agent/<slug>-<id> with one commit in your repo
```

---

## 1. Design decisions

| Decision | Choice | Why | Why not the alternative |
| :--- | :--- | :--- | :--- |
| **Write path** | Two tools: `draft_change`, then `apply_change`[cite: 8] | The draft changes nothing in your repo[cite: 8]. It validates and stores a proposal[cite: 8]. Only `apply_change` is write-risk, so the human approves a concrete, already-tested diff[cite: 8]. | **One `write_file` tool**: approval happens before anyone knows whether the code works, and the human reads raw arguments, not a diff[cite: 8]. |
| **What approval shows** | A preview (the diff and validation verdict) attached to the approval request[cite: 8] | People approve what they can read[cite: 8]. `apply_change` only carries a proposal id, so the registry produces the preview[cite: 8]. | **Showing `{"proposal_id": "ab12..."}`**: makes approval meaningless[cite: 8]. |
| **Validation** | Run the affected tests in a sandbox with the files overlaid[cite: 8] | "The agent wrote a test" and "the test works" are different claims[cite: 8]. `apply_change` refuses unless validation passed[cite: 8]. | **Applying first and finding out in CI**[cite: 8]. |
| **Path policy** | Allowlist `tests/`, `framework/`, `test_data/`[cite: 8]. Deny `conftest.py`, `.github`, `.env`, keys, `config/`[cite: 8] | Shared fixtures and CI config affect everything and need a human author[cite: 8]. | **A denylist-only policy**: misses new sensitive files[cite: 8]. |
| **Content checks** | AST-based static check (syntax, forbidden imports and calls, no `from conftest import`) plus convention warnings[cite: 8] | Cheap, deterministic, no LLM needed[cite: 8]. The `from conftest import` rule exists because of the real bug you hit in Phase 4[cite: 8]. | **Regex on source**: misses aliases[cite: 8]. **An LLM reviewer**: slow and unreliable on small models[cite: 8]. |
| **Result of the apply** | A local branch with one commit, never a push[cite: 8] | Easy to review (`git diff`), easy to discard (`git branch -D`)[cite: 8]. | **Pushing or opening PRs**: needs credentials[cite: 8]. That is a later, optional step[cite: 8]. |
| **Skills** | Playbooks appended to the system prompt per task (`--skill`)[cite: 8] | Fixed procedures for known jobs, with the same graph, budgets and approval[cite: 8]. | **A separate agent per skill**: duplicates all the safety logic[cite: 8]. |
| **MCP exposure** | Write-risk tools hidden from MCP unless `QAP_MCP_ALLOW_WRITE=true`[cite: 8] | The approval gate lives in our agent graph[cite: 8]. An MCP host calling `apply_change` directly would bypass it[cite: 8]. | **Exposing everything and hoping the host asks**[cite: 8]. |

> **What the static check is and isn't:** It is a guardrail against accidents and sloppy model output[cite: 8]. It isn't a sandbox against hostile code, because `getattr` tricks defeat any AST check[cite: 8]. The real protections are the human diff review and the fact that code runs only in the throwaway worktree[cite: 8].

---

## 2. Setup

```bash
source .venv/bin/activate
```

### `core/errors.py` (append)

```python
class ChangeRejectedError(ExecutionError):
    """A proposed change was refused. Carries what an agent needs to react."""

    def __init__(
        self, code: str, message: str, retryable: bool = False, hint: str | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.hint = hint
```

### `core/settings.py` (add inside Settings)

```python
    proposals_dir: Path = Path(".data/proposals")
    mcp_allow_write: bool = False
```

### `.env.example` (add, and use these values in `.env` for this phase)

```bash
QAP_PROPOSALS_DIR=.data/proposals
QAP_MCP_ALLOW_WRITE=false                # hosts using MCP must bring their own approval step

# Skills read files and write whole files, so they need more room than Q&A:
QAP_AGENT_MAX_STEPS=16
QAP_AGENT_MAX_TOOL_CALLS=24
QAP_AGENT_TOOL_OUTPUT_CHARS=6000
QAP_LLM_NUM_CTX=16384                    # uses more RAM
```

### `tools/registry.py` (three edits)

1. `MAX_STRING_CHARS = 6000` (it was 2000, which would cut file contents in half)[cite: 8].
2. In the import from `core.errors`, add `ChangeRejectedError`, and in `_map_exception`, directly after the `ToolFailure` branch[cite: 8]:

```python
    if isinstance(exc, ChangeRejectedError):
        return ToolError(exc.code, str(exc), exc.retryable, exc.hint)
```

3. Add this method to `ToolRegistry`[cite: 8]:

```python
    def preview(
        self, name: str, arguments: dict[str, Any] | None, allowed: set[str] | None = None
    ) -> str | None:
        """Human-readable description of what a tool call WOULD do. Read-only, redacted."""
        spec = self._tools.get(name)
        if spec is None or spec.preview is None or (allowed is not None and name not in allowed):
            return None
        try:
            args = spec.args_model.model_validate(arguments or {})
            return sanitize(spec.preview(args), 4000)
        except Exception as exc:
            log.warning("tool_preview_failed", tool=name, error=sanitize(str(exc), 200))
            return None
```

### `tools/base.py` (`ToolSpec` gets an optional preview)

```python
    risk: Risk = Risk.READ
    preview: Callable[[Any], str] | None = None
```

### `execution/workspace.py` (edits)

**a) Replace the constants block and `check_writable`, then add `check_readable` and `write_files`[cite: 8]:**

```python
DEFAULT_WRITABLE = ("tests/*", "framework/*", "test_data/*")
READABLE = (
    "tests/*", "framework/*", "test_data/*", "config/*",
    "conftest.py", "pytest.ini", "README.md", "requirements.txt", "Makefile",
)
READABLE_SUFFIXES = frozenset({".py", ".json", ".yaml", ".yml", ".md", ".txt", ".ini", ".cfg"})
DENIED_PARTS = frozenset({".git", ".github"})
DENIED_NAMES = frozenset({"conftest.py"})     # shared fixtures need a human author
DENIED_SUFFIXES = frozenset({".pem", ".key"})


def _split_safe(rel_path: str) -> PurePosixPath:
    raw = rel_path.replace("\\", "/").strip()
    path = PurePosixPath(raw.strip("/"))
    if raw.startswith("/") or ".." in path.parts:
        raise ExecutionError(f"Illegal path: {rel_path}")
    return path


def check_writable(rel_path: str, allow: tuple[str, ...] = DEFAULT_WRITABLE) -> str:
    """Returns the normalised path, or raises. Used before the agent writes any file."""
    path = _split_safe(rel_path)
    if not path.parts:
        raise ExecutionError(f"Illegal path: {rel_path}")
    blocked = (
        DENIED_PARTS & set(path.parts)
        or path.name.startswith(".env")
        or path.name in DENIED_NAMES
        or path.suffix in DENIED_SUFFIXES
    )
    if blocked:
        raise ExecutionError(f"Writing to {rel_path} is not allowed")
    if not any(fnmatchcase(path.as_posix(), pattern) for pattern in allow):
        raise ExecutionError(f"{rel_path} is outside the writable areas {list(allow)}")
    return path.as_posix()


def check_readable(rel_path: str) -> str:
    """Normalised path ('' means the repository root), or raises."""
    path = _split_safe(rel_path)
    if not path.parts or str(path) == ".":
        return ""
    if DENIED_PARTS & set(path.parts) or path.name.startswith(".env"):
        raise ExecutionError(f"Reading {rel_path} is not allowed")
    if path.suffix in DENIED_SUFFIXES:
        raise ExecutionError(f"Reading {rel_path} is not allowed")
    roots = {p.split("/")[0] for p in READABLE if p.endswith("/*")}
    text = path.as_posix()
    if text in roots or any(fnmatchcase(text, pattern) for pattern in READABLE):
        return text
    raise ExecutionError(f"{rel_path} is outside the readable areas {list(READABLE)}")


def write_files(
    ws: Workspace, files: dict[str, str], allow: tuple[str, ...] = DEFAULT_WRITABLE
) -> list[str]:
    """Writes files into a workspace, re-checking every path (including symlink escapes)."""
    written: list[str] = []
    for rel, content in files.items():
        norm = check_writable(rel, allow)
        target = ws.resolve(norm)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        written.append(norm)
    return written
```

**b) Replace `_git` and add four methods to `WorkspaceManager`[cite: 8]:**

```python
    def _git(self, *args: str, cwd: Path | None = None, strip: bool = True) -> str:
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        label = next((a for a in args if not a.startswith("-") and "=" not in a), args[0])
        try:
            proc = subprocess.run(
                ["git", *args], cwd=cwd or self.repo, env=env, capture_output=True,
                encoding="utf-8", errors="replace", timeout=120,
            )
        except FileNotFoundError:
            raise ExecutionError("git is not installed or not on PATH") from None
        except subprocess.TimeoutExpired:
            raise ExecutionError(f"git {label} timed out") from None
        if proc.returncode != 0:
            raise ExecutionError(f"git {label} failed: {proc.stderr.strip()[:500]}")
        return proc.stdout.strip() if strip else proc.stdout

    def resolve_commit(self, ref: str | None = None) -> str:
        ref = ref or "HEAD"
        if not REF_PATTERN.match(ref):
            raise ExecutionError(f"Invalid git ref: {ref!r}")
        return self._git("rev-parse", "--verify", f"{ref}^{{commit}}")

    def entry_type(self, commit: str, path: str) -> str | None:
        """'blob' (file), 'tree' (folder) or None, as of a commit."""
        out = self._git("ls-tree", commit, "--", path)
        return out.split()[1] if out else None

    def read_file(self, commit: str, path: str) -> str:
        return self._git("show", f"{commit}:{path}", strip=False)

    def list_files(self, commit: str, prefix: str = "") -> list[str]:
        args = ["ls-tree", "-r", "--name-only", commit]
        if prefix:
            args += ["--", f"{prefix.rstrip('/')}/"]
        return [line for line in self._git(*args).splitlines() if line]

    def commit(self, ws: Workspace, paths: list[str], message: str) -> str:
        """Commits exactly the given paths inside a workspace and returns the new SHA."""
        self._git("add", "--", *paths, cwd=ws.path)
        self._git(
            "-c", "user.name=qa-agent",
            "-c", "user.email=qa-agent@localhost",
            "-c", "core.hooksPath=/dev/null",
            "-c", "commit.gpgsign=false",
            "commit", "-q", "-m", message, cwd=ws.path,
        )
        return self._git("rev-parse", "HEAD", cwd=ws.path)
```

### `execution/service.py` (run with overlaid files)

Add `write_files` to the workspace import[cite: 8]. Then change three spots[cite: 8]:

```python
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

    def _execute(
        self, exec_id: str, spec: RunSpec, timeout_s: int, overlay: dict[str, str] | None = None
    ) -> RunResult:
```

and inside `_execute`, right after `with self.workspaces.temporary(ref) as ws:` add[cite: 8]:

```python
            if overlay:
                write_files(ws, overlay)      # re-validated: same allowlist as apply
```

---

## 3. The change service

### `src/qa_platform/execution/checks.py`

```python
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
FORBIDDEN_CALLS = frozenset({
    "eval", "exec", "__import__", "os.system", "os.popen",
    "os.remove", "os.unlink", "os.rmdir", "shutil.rmtree",
})
_SELECTOR = re.compile(r"\.locator\(|\bget_by_\w+\(|query_selector")


@dataclass(frozen=True)
class FileChange:
    path: str
    content: str


@dataclass
class CheckReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)   # normalised path -> normalised text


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
        if not re.search(r"^\s*(async\s+)?def test_", content, re.MULTILINE):
            report.warnings.append(f"{path}: no test functions found")
        if "pytest.mark.smoke" not in content and "pytest.mark.regression" not in content:
            report.warnings.append(f"{path}: no smoke/regression marker on any test")
        if "time.sleep" in content:
            report.warnings.append(f"{path}: time.sleep used. Use expect() auto-waiting")
        if path.startswith("tests/ui/") and _SELECTOR.search(content):
            report.warnings.append(f"{path}: selectors in a test. They belong in page objects")
        if re.search(r"pytest\.mark\.(skip|skipif|xfail)|pytest\.(skip|xfail)\(", content):
            report.warnings.append(f"{path}: skip/xfail used. A skipped test verifies nothing")


def static_check(
    files: list[FileChange], allow: tuple[str, ...] = DEFAULT_WRITABLE
) -> CheckReport:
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
```

### `src/qa_platform/execution/changes.py`

```python
"""Controlled changes to the target repo: browse -> draft (validated) -> apply (branch)."""
from __future__ import annotations

import difflib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from qa_platform.core.errors import ChangeRejectedError, ExecutionError
from qa_platform.core.logging import get_logger
from qa_platform.execution.checks import FileChange, static_check
from qa_platform.execution.models import RunSpec
from qa_platform.execution.service import ExecutionService
from qa_platform.execution.workspace import (
    DEFAULT_WRITABLE,
    READABLE_SUFFIXES,
    check_readable,
    write_files,
)
from qa_platform.storage.models import new_id

log = get_logger(__name__)
MAX_LIST = 80
MAX_READ_LINES = 120
MAX_READ_CHARS = 2800
MAX_PREVIEW_DIFF = 3000
PASSING = ("passed", "skipped")
_ID = re.compile(r"^[a-f0-9]{32}$")
_API_DATA = re.compile(r"^test_data/api/([A-Za-z0-9_]+)/[^/]+\.json$")
API_TEST_FILE = "tests/api/test_api_cases.py"


def branch_for(title: str, proposal_id: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] or "change"
    return f"qa-agent/{slug}-{proposal_id[:8]}"


def make_diff(path: str, old: str | None, new: str) -> str:
    before = old.splitlines(keepends=True) if old is not None else []
    return "".join(difflib.unified_diff(
        before, new.splitlines(keepends=True),
        fromfile="/dev/null" if old is None else f"a/{path}", tofile=f"b/{path}",
    ))


def _count(diff: str) -> tuple[int, int]:
    added = sum(1 for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---"))
    return added, removed


def _readable(path: str) -> bool:
    try:
        check_readable(path)
    except ExecutionError:
        return False
    return True


class ChangeService:
    def __init__(
        self, execution: ExecutionService, proposals_dir: Path,
        allow: tuple[str, ...] = DEFAULT_WRITABLE,
    ) -> None:
        self.execution = execution
        self.workspaces = execution.workspaces
        self.dir = proposals_dir
        self.allow = allow

    # ---------------------------------------------------------------- browse
    def browse(self, path: str = "", start_line: int = 1, ref: str | None = None) -> dict[str, Any]:
        """Reads COMMITTED code only (not your working copy)."""
        rel = check_readable(path)
        commit = self.workspaces.resolve_commit(ref or self.execution.default_ref)
        kind = "tree" if rel == "" else self.workspaces.entry_type(commit, rel)
        if kind is None:
            raise ChangeRejectedError(
                "not_found", f"{rel} does not exist at commit {commit[:8]}.",
                hint="Browse the parent folder to see what exists.")
        if kind == "tree":
            files = [f for f in self.workspaces.list_files(commit, rel) if _readable(f)]
            return {"type": "directory", "path": rel or ".", "count": len(files),
                    "files": files[:MAX_LIST], "truncated": len(files) > MAX_LIST}
        if PurePosixPath(rel).suffix.lower() not in READABLE_SUFFIXES:
            raise ChangeRejectedError("unsupported_file", f"{rel} is not a readable text file.")
        lines = self.workspaces.read_file(commit, rel).splitlines()
        start = max(1, start_line)
        chunk: list[str] = []
        size = 0
        for line in lines[start - 1 : start - 1 + MAX_READ_LINES]:
            line = line[:MAX_READ_CHARS]
            if chunk and size + len(line) + 1 > MAX_READ_CHARS:
                break
            chunk.append(line)
            size += len(line) + 1
        end = start - 1 + len(chunk)
        return {"type": "file", "path": rel, "commit": commit[:8], "start_line": start,
                "end_line": end, "total_lines": len(lines), "content": "\n".join(chunk),
                "next_start_line": end + 1 if end < len(lines) else None}

    # ----------------------------------------------------------------- draft
    def draft(
        self, title: str, files: list[FileChange], *, node_ids: tuple[str, ...] = (),
        keyword: str | None = None, env: str | None = None, ref: str | None = None,
    ) -> dict[str, Any]:
        title = " ".join(title.split())
        if not 5 <= len(title) <= 80 or not title.isprintable():
            raise ChangeRejectedError("invalid_arguments", "title must be 5-80 printable characters",
                                      True)
        commit = self.workspaces.resolve_commit(ref or self.execution.default_ref)
        report = static_check(files, self.allow)
        if report.errors:
            raise ChangeRejectedError(
                "static_check_failed", "; ".join(report.errors)[:900], True,
                "Fix the listed problems and call draft_change again.")

        changed: dict[str, str] = {}
        stats: list[dict[str, Any]] = []
        diffs: list[str] = []
        for path, new in report.files.items():
            kind = self.workspaces.entry_type(commit, path)
            if kind == "tree":
                raise ChangeRejectedError("invalid_arguments", f"{path} is a folder", True)
            old = self.workspaces.read_file(commit, path) if kind == "blob" else None
            if old is not None and old == new:
                report.warnings.append(f"{path}: identical to the committed file, skipped")
                continue
            diff = make_diff(path, old, new)
            added, removed = _count(diff)
            changed[path] = new
            diffs.append(diff)
            stats.append({"path": path, "new": old is None, "added": added, "removed": removed})
        if not changed:
            raise ChangeRejectedError("no_changes", "Nothing would change in the repo.", False)

        validation = self._validate(changed, node_ids, keyword, env, commit)
        pid = new_id()
        data = {
            "id": pid, "title": title, "base_commit": commit,
            "created_at": datetime.now(UTC).isoformat(), "files": changed, "stats": stats,
            "warnings": report.warnings, "validation": validation, "diff": "\n".join(diffs),
        }
        folder = self.dir / pid
        folder.mkdir(parents=True)
        (folder / "proposal.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        (folder / "diff.patch").write_text(data["diff"], encoding="utf-8")
        ok = validation["status"] in PASSING
        return {
            "proposal_id": pid, "title": title, "base_commit": commit[:8],
            "files": stats, "warnings": report.warnings[:10], "validation": validation,
            "next_step": (
                "Call apply_change with this proposal_id. A human reviews the diff first."
                if ok else
                "Validation did not pass. Fix the files and call draft_change again. "
                "Use get_run_result with validation.run_id for details."
            ),
        }

    def _validate(
        self, changed: dict[str, str], node_ids: tuple[str, ...], keyword: str | None,
        env: str | None, commit: str,
    ) -> dict[str, Any]:
        picks = list(node_ids) or [
            p for p in changed
            if p.startswith("tests/") and p.endswith(".py")
            and PurePosixPath(p).name.startswith("test_")
        ]
        if not picks:
            apis = sorted({m.group(1) for p in changed if (m := _API_DATA.match(p))})
            if len(apis) == 1:
                picks = [API_TEST_FILE]
                keyword = keyword or apis[0]
        if not picks:
            return {"status": "skipped",
                    "reason": "No tests to run. Pass node_ids to validate this change."}
        spec = RunSpec(target="all", suite="all", env=env, node_ids=tuple(picks),
                       keyword=keyword, ref=commit)
        result = self.execution.run_tests(spec, overlay=changed)
        status, note = result.status, result.note
        if status == "passed" and result.passed == 0:
            status = "no_tests"
            note = "Every selected test was skipped, so nothing was verified."
        return {
            "status": status, "run_id": result.run_id, "total": result.total,
            "passed": result.passed, "failed": result.failed, "errors": result.errors,
            "failures": [{"test": c.nodeid, "message": c.message[:200]}
                         for c in result.cases if c.status in ("failed", "error")][:5],
            "note": note,
        }

    # --------------------------------------------------------- preview, apply
    def _load(self, proposal_id: str) -> dict[str, Any]:
        if not _ID.match(proposal_id):
            raise ChangeRejectedError("invalid_arguments", "proposal_id must be 32 hex characters",
                                      True)
        path = self.dir / proposal_id / "proposal.json"
        if not path.exists():
            raise ChangeRejectedError("not_found", f"No proposal {proposal_id}.",
                                      hint="Use the proposal_id returned by draft_change.")
        return json.loads(path.read_text(encoding="utf-8"))

    def preview(self, proposal_id: str) -> str:
        """What a human reads before approving apply_change."""
        d = self._load(proposal_id)
        v = d["validation"]
        verdict = ("SKIPPED: no tests were run" if v["status"] == "skipped"
                   else f"{v['status'].upper()}: {v['passed']} of {v['total']} passed")
        lines = [
            f"Change: {d['title']}",
            f"Creates branch {branch_for(d['title'], proposal_id)} from commit "
            f"{d['base_commit'][:8]}. Nothing is pushed or merged.",
            f"Validation: {verdict}",
        ]
        lines += [f"  {s['path']} ({'new' if s['new'] else 'modified'}, "
                  f"+{s['added']} -{s['removed']})" for s in d["stats"]]
        if d["warnings"]:
            lines.append("Warnings: " + "; ".join(d["warnings"][:5]))
        diff = d["diff"]
        if len(diff) > MAX_PREVIEW_DIFF:
            diff = diff[:MAX_PREVIEW_DIFF] + f"\n... truncated. Full diff: {self.dir / proposal_id}"
        return "\n".join([*lines, "", diff])

    def apply(self, proposal_id: str) -> dict[str, Any]:
        d = self._load(proposal_id)
        status = d["validation"]["status"]
        if status not in PASSING:
            raise ChangeRejectedError(
                "validation_not_passed", f"Validation status is '{status}'. Refusing to apply.",
                False, "Draft a corrected change first.")
        folder = self.dir / proposal_id
        marker = folder / "applied.json"
        try:                                           # atomic: only one apply can win
            os.close(os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            raise ChangeRejectedError("already_applied", "This proposal was already applied.",
                                      False, "Draft a new change if more edits are needed.") from None

        branch = branch_for(d["title"], proposal_id)
        message = (f"{d['title']}\n\nProposed by the QA agent. Proposal {proposal_id}. "
                   f"Validation: {status}.")
        ws = None
        try:
            ws = self.workspaces.create(d["base_commit"], branch=branch)
            paths = write_files(ws, d["files"], self.allow)
            commit = self.workspaces.commit(ws, paths, message)
        except Exception:
            if ws is not None:
                self.workspaces.remove(ws, delete_branch=True)
            marker.unlink(missing_ok=True)
            raise
        self.workspaces.remove(ws)                      # the BRANCH stays, the checkout goes
        marker.write_text(json.dumps({"branch": branch, "commit": commit}), encoding="utf-8")
        log.info("change_applied", branch=branch, commit=commit[:8], files=len(paths))
        return {
            "branch": branch, "commit": commit[:8], "files": paths,
            "review": f"git diff {d['base_commit'][:8]}...{branch}",
            "note": "Local branch only. Nothing was pushed or merged. A human must review it.",
        }
```

### `execution/factory.py` (add)

```python
from qa_platform.execution.changes import ChangeService


@lru_cache(maxsize=1)
def get_change_service() -> ChangeService:
    s = get_settings()
    return ChangeService(get_execution_service(), s.proposals_dir.resolve())
```

and add `get_change_service` to the list in `reset_execution_caches`[cite: 8]:

```python
def reset_execution_caches() -> None:
    get_execution_service.cache_clear()
    get_change_service.cache_clear()
```

---

## 4. The three new tools

### `tools/qa_tools.py` (edits)

**Imports (add):**

```python
from pydantic import BaseModel, ConfigDict, Field

from qa_platform.core.errors import ConfigurationError
from qa_platform.execution.changes import ChangeService
from qa_platform.execution.checks import FileChange
```

**Replace `Services`:**

```python
def _no_changes() -> ChangeService:
    raise ConfigurationError("Change tools are not configured.")


@dataclass(frozen=True)
class Services:
    """Callables, not objects: nothing heavy (Qdrant, git) is built until a tool needs it."""

    execution: Callable[[], ExecutionService]
    retriever: Callable[[], HybridRetriever]
    rag: Callable[[], RagService]
    changes: Callable[[], ChangeService] = _no_changes
```

**Argument schemas:**

```python
class BrowseRepoArgs(ToolArgs):
    path: str = Field("", max_length=200, description=(
        "File or folder relative to the repo root, e.g. framework/pages or "
        "tests/ui/test_login.py. Empty lists everything readable."))
    start_line: int = Field(1, ge=1, le=100000, description="First line to read (files).")
    ref: str | None = Field(None, max_length=200, description="Git ref. Default: configured.")


class FileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=3, max_length=200, description="Path relative to the repo root.")
    content: str = Field(min_length=1, max_length=30000, description="COMPLETE new file content.")


class DraftChangeArgs(ToolArgs):
    title: str = Field(min_length=5, max_length=80, description="Short summary of the change.")
    files: list[FileInput] = Field(min_length=1, max_length=10)
    node_ids: list[str] = Field(default_factory=list, max_length=20, description=(
        "Tests that prove the change works, e.g. tests/ui/test_x.py::test_y. "
        "Defaults to the new/changed test files."))
    keyword: str | None = Field(None, max_length=120, description="pytest -k expression.")
    env: str | None = Field(None, max_length=31, description="Environment name, e.g. qa.")
    ref: str | None = Field(None, max_length=200, description="Git ref. Default: configured.")


class ApplyChangeArgs(ToolArgs):
    proposal_id: str = Field(pattern=r"^[a-f0-9]{32}$", description="From draft_change.")
```

**Handlers and descriptions:**

```python
def _browse(svc: Services, a: BrowseRepoArgs) -> dict[str, Any]:
    return svc.changes().browse(a.path, a.start_line, a.ref)


def _draft(svc: Services, a: DraftChangeArgs) -> dict[str, Any]:
    files = [FileChange(f.path, f.content) for f in a.files]
    return svc.changes().draft(
        a.title, files, node_ids=tuple(a.node_ids), keyword=a.keyword, env=a.env, ref=a.ref)


def _apply(svc: Services, a: ApplyChangeArgs) -> dict[str, Any]:
    return svc.changes().apply(a.proposal_id)


def _apply_preview(svc: Services, a: ApplyChangeArgs) -> str:
    return svc.changes().preview(a.proposal_id)


BROWSE_DESC = (
    "Read the automation repo (committed code): list a folder or read a file in chunks.\n"
    "Use it to learn existing page objects, fixtures, test style and test data before writing "
    "anything. Readable: tests/, framework/, test_data/, config/ and a few root files. Long "
    "files come in chunks: continue with start_line = next_start_line."
)
DRAFT_DESC = (
    "Prepare a change to the automation repo WITHOUT modifying it.\n"
    "Checks your files (syntax, allowed paths, conventions), runs the affected tests in a "
    "sandbox with your files applied, and stores the result as a proposal. Writable areas: "
    "tests/, framework/, test_data/ (never conftest.py, config or CI). Send COMPLETE file "
    "contents, not diffs. Pass node_ids of tests that prove the change (for refactors, include "
    "the EXISTING tests that use the code). Read validation.status: passed | skipped | failed | "
    "error | no_tests. Only passed or skipped proposals can be applied."
)
APPLY_DESC = (
    "Apply a validated proposal: creates a local git branch with one commit.\n"
    "A human reviews the diff and must approve first. Nothing is pushed or merged. If the "
    "human rejects it, do not retry: explain what you could not do."
)
```

**Register them at the end of `build_registry` (before `return reg`)[cite: 8]:**

```python
    reg.register(ToolSpec(
        name="browse_repo", description=BROWSE_DESC, args_model=BrowseRepoArgs,
        handler=partial(_browse, services), risk=Risk.READ))
    reg.register(ToolSpec(
        name="draft_change", description=DRAFT_DESC, args_model=DraftChangeArgs,
        handler=partial(_draft, services), risk=Risk.EXECUTE))
    reg.register(ToolSpec(
        name="apply_change", description=APPLY_DESC, args_model=ApplyChangeArgs,
        handler=partial(_apply, services), risk=Risk.WRITE,
        preview=partial(_apply_preview, services)))
```

### `tools/factory.py`

```python
from qa_platform.execution.factory import get_change_service, get_execution_service
...
    services = Services(
        execution=get_execution_service, retriever=get_retriever, rag=get_rag_service,
        changes=get_change_service,
    )
```

### `mcp_server/server.py` (write tools stay out unless enabled)

**Replace `resolve_allowed`[cite: 8]:**

```python
def _risk(registry: ToolRegistry, name: str) -> Risk:
    spec = registry.get(name)
    assert spec is not None
    return spec.risk


def resolve_allowed(
    registry: ToolRegistry, names: list[str], read_only: bool, allow_write: bool = False
) -> set[str]:
    """Least privilege: decide which tools this server instance exposes."""
    allowed = set(names) if names else set(registry.names())
    unknown = allowed - set(registry.names())
    if unknown:
        raise ConfigurationError(f"Unknown tool(s) in QAP_MCP_TOOLS: {sorted(unknown)}")
    if not allow_write:
        writers = {n for n in allowed if _risk(registry, n) is Risk.WRITE}
        if writers & set(names):
            raise ConfigurationError(
                f"Tool(s) {sorted(writers & set(names))} change the repo (write risk). "
                "Set QAP_MCP_ALLOW_WRITE=true to expose them. The approval gate lives in the "
                "agent, so an MCP host must then provide its own approval step.")
        allowed -= writers
    if read_only:
        allowed = {n for n in allowed if _risk(registry, n) is Risk.READ}
    return allowed
```

and in `main()`: `allowed = resolve_allowed(registry, names, s.mcp_read_only, s.mcp_allow_write)`[cite: 8].

---

## 5. Skills and the agent

### Agent Edits

* **`agent/state.py`:** add `skill: str | None`[cite: 8].
* **`agent/graph.py`:** four small edits[cite: 8].
  * Signature: add `skills: dict[str, str] | None = None` after `system_prompt`[cite: 8].
  * Under `prompt = ...` add[cite: 8]:

```python
    skill_texts = dict(skills or {})

    def system_text(state: AgentState) -> str:
        name = state.get("skill")
        if name and name in skill_texts:
            return f"{prompt}\n\n# Active skill: {name}\n{skill_texts[name]}"
        return prompt
```

  * In `call_model`: `messages = [SystemMessage(content=system_text(state)), *state["messages"]]`[cite: 8].
  * In `approval`, replace the `proposed = ...` line[cite: 8]:

```python
        proposed = []
        for call in last.tool_calls:
            item: dict[str, Any] = {"tool": call["name"], "args": call["args"]}
            preview = registry.preview(call["name"], call["args"], allowed)
            spec = registry.get(call["name"])
            if preview:
                item["preview"] = preview
            elif spec is not None and spec.preview is not None:
                item["preview"] = "PREVIEW UNAVAILABLE. Do not approve a change you cannot see."
            proposed.append(item)
```

* **`agent/service.py`:**

```python
    def __init__(self, graph: Any, limits: AgentLimits, skills: tuple[str, ...] = ()) -> None:
        self.graph = graph
        self.limits = limits
        self.skills = tuple(skills)
        self.recursion_limit = limits.max_steps * 3 + 6

    def run(
        self, task: str, thread_id: str | None = None, skill: str | None = None
    ) -> AgentResult:
        if skill is not None and skill not in self.skills:
            raise AgentError(f"Unknown skill '{skill}'. Available: {list(self.skills)}")
        thread_id = thread_id or new_id()
        if self._pending(self._config(thread_id)) is not None:
            raise AgentError("This thread is waiting for an approval. Resume it first.")
        payload = {
            "messages": [HumanMessage(content=task)],
            "steps": 0, "tool_calls_made": 0, "seen": {},
            "approved": None, "stop_reason": None,
            "skill": skill,
        }
        return self._drive(payload, thread_id, task)
```

* **`agent/factory.py`:**

```python
from qa_platform.core.prompts import load_prompt

SKILLS = ("generate_tests", "add_api_cases", "refactor")
```

and in `get_agent_service`[cite: 8]:

```python
    skills = {name: load_prompt(f"skill_{name}.v1") for name in SKILLS}
    graph = build_agent_graph(
        get_chat_model(), registry, allowed=names or None, limits=limits,
        checkpointer=_checkpointer(s), skills=skills,
    )
    return AgentService(graph, limits, skills=SKILLS)
```

### Prompts

* **`configs/prompts/qa_agent.v2.md`:**

```markdown
Tools: search_knowledge and ask_knowledge (requirements, test cases, framework
conventions), list_tests, run_tests, get_run_result, browse_repo (read the automation repo),
draft_change and apply_change (propose and apply repo changes).

9. The repo changes only through draft_change, then apply_change. Never apply a proposal
   whose validation did not pass. If a human rejects apply_change, do not retry it.
```

* **`configs/prompts/skill_generate_tests.v1.md`:**

```markdown
Goal: turn a requirement or test case from the knowledge base into automated tests, as a
reviewable change.

1. search_knowledge for the requirement (use the ID if the user gave one). Note the REQ/TC ids.
   If it is not documented, say so and stop. Never invent requirements.
2. browse_repo "framework/pages" and "tests/ui" (API tests: "test_data/api"). Read at most 3
   files. Reuse existing page objects and fixtures and copy their style.
3. Write the smallest new test file. Rules: name it test_<area>_<topic>.py, mark every test
   smoke or regression, use the soft fixture for independent checks and expect() for
   preconditions, no selectors or URLs or secrets in tests, never import from conftest.
4. If a page object lacks a method you need, add the smallest method (send the whole file).
5. draft_change with COMPLETE file contents and node_ids of the new tests.
6. validation.status passed: call apply_change. Failed: read the message with get_run_result
   (validation.run_id and the test name), fix once, draft again. Maximum 2 drafts. Never apply
   a change whose validation did not pass.
7. Final answer: branch name, files, what each test covers (cite REQ/TC ids), and that a human
   must review and merge. Do not claim a test passes unless validation says so.
```

* **`configs/prompts/skill_add_api_cases.v1.md`:**

```markdown
Goal: add API test cases. API tests are data driven: cases live in
test_data/api/<api_name>/cases.json and need NO Python change.

1. browse_repo "test_data/api/<api_name>" and read api.json, cases.json and the schema files.
   If the API folder does not exist, say so and stop.
2. Append new cases using exactly the existing fields (method, headers, expectedCode,
   queryParam, pathParam, body, respBody, authType, testCase, caseType, suite, enabled).
   Never remove or edit existing cases. Never put real secrets in data: use {env:NAME}.
3. draft_change with the COMPLETE updated cases.json, node_ids ["tests/api/test_api_cases.py"]
   and keyword set to the api folder name.
4. passed: apply_change. failed: read the failing case message, fix once, draft again.
5. Final answer: branch, the cases added, and the expected status of each.
```

* **`configs/prompts/skill_refactor.v1.md`:**

```markdown
Goal: refactor automation code without changing behaviour.

1. browse_repo to read the file and every file that uses it (you cannot grep: browse the
   likely folders). List the callers before changing anything.
2. Make the smallest change that achieves the goal. Do not rename public methods unless asked.
   If a rename is asked, update every caller in the same change.
3. draft_change with COMPLETE contents of every changed file. node_ids MUST include existing
   tests that exercise the code, because only they prove behaviour is unchanged.
4. passed: apply_change. failed: read the failure, fix once, draft again. Otherwise stop and
   report. Never apply a failing change.
5. Final answer: branch, what changed, which tests proved it.
```

### API and CLI

* **`api/app.py`:**

```python
    skill: str | None = Field(default=None, pattern=r"^[a-z_]{1,40}$")

    return AgentResultOut(**asdict(agent.run(body.task, body.thread_id, body.skill)))
```

* **`cli.py`:**

```python
from qa_platform.agent.factory import SKILLS, get_agent_service
from qa_platform.execution.factory import get_change_service

def _ask_human(pending: dict, auto_yes: bool) -> tuple[bool, str | None]:
    for call in pending.get("calls", []):
        print(f"  {call['tool']}  {json.dumps(call['args'])}")
        if call.get("preview"):
            print("\n" + call["preview"] + "\n")
    if auto_yes:
        return True, "auto-approved with --yes"
    try:
        answer = input("Approve? [y/N] ").strip().lower()
    except EOFError:
        answer = ""
    return answer in ("y", "yes"), None if answer in ("y", "yes") else "rejected in terminal"


def cmd_proposal(proposal_id: str) -> int:
    print(get_change_service().preview(proposal_id))
    return 0


# In main() / parser definition:
    ag.add_argument("--skill", choices=SKILLS, default=None, help="use a task playbook")
    pr = sub.add_parser("proposal", help="show a stored change proposal")
    pr.add_argument("proposal_id")

# Dispatch:
        if args.command == "agent":
            return cmd_agent(args.text, args.thread, args.yes, args.skill)
        if args.command == "proposal":
            return cmd_proposal(args.proposal_id)
```

---

## 6. Tests

### Edits to existing tests

* **`tests/unit/test_qa_tools.py`:**

```python
    assert reg.names() == [
        "search_knowledge", "ask_knowledge", "list_tests", "run_tests", "get_run_result",
        "browse_repo", "draft_change", "apply_change",
    ]
    assert reg.get("apply_change").risk.value == "write"
    assert reg.get("apply_change").preview is not None
    assert reg.get("draft_change").risk.value == "execute"
```

* **`tests/unit/test_api.py`:**

```python
    def run(self, task, thread_id=None, skill=None):
```

* **`tests/unit/agent_fakes.py`:**

```python
def make_agent_registry() -> tuple[ToolRegistry, dict[str, int]]:
    calls = {"echo": 0, "deploy": 0}

    def echo(a):
        calls["echo"] += 1
        return {"echo": a.text}

    def deploy(a):
        calls["deploy"] += 1
        return {"deployed": a.target}

    reg = ToolRegistry()
    reg.register(ToolSpec("echo", "Echo text.", EchoArgs, echo, Risk.READ))
    reg.register(
        ToolSpec(
            "deploy", "Deploy something.", DeployArgs, deploy, Risk.WRITE,
            preview=lambda a: f"Would deploy {a.target}",
        )
    )
    return reg, calls
```

* **`tests/unit/test_agent.py`:**

```python
def make_service(script=None, *, model=None, limits=None, allowed=None, skills=None):
    registry, calls = make_agent_registry()
    model = model or ScriptedChat(script=script)
    limits = limits or AgentLimits()
    graph = build_agent_graph(
        model, registry, allowed=allowed, limits=limits, checkpointer=MemorySaver(),
        system_prompt="You are a test agent.", skills=skills,
    )
    return AgentService(graph, limits, skills=tuple(skills or ())), model, calls
```

### New tests

* **Append to `tests/unit/test_agent.py`:**

```python
def test_approval_request_shows_a_preview_of_the_action(db):
    service, _, _ = make_service([tool_msg(("deploy", {"target": "qa"}))])
    paused = service.run("deploy")
    assert paused.pending_approval["calls"][0]["preview"] == "Would deploy qa"


def test_skill_playbook_is_added_to_the_system_prompt(db):
    service, model, _ = make_service(
        [AIMessage(content="ok")], skills={"generate_tests": "PLAYBOOK-XYZ"})
    service.run("write tests", skill="generate_tests")
    service.run("plain question")
    assert "PLAYBOOK-XYZ" in model.seen[0][0].content
    assert "PLAYBOOK-XYZ" not in model.seen[1][0].content


def test_unknown_skill_is_rejected(db):
    service, _, _ = make_service([AIMessage(content="ok")], skills={"a": "x"})
    with pytest.raises(AgentError, match="Unknown skill"):
        service.run("hi", skill="nope")


def test_missing_preview_is_flagged_not_hidden(db):
    from dataclasses import replace
    registry, _ = make_agent_registry()
    registry._tools["deploy"] = replace(registry.get("deploy"), preview=lambda a: 1 / 0)
    limits = AgentLimits()
    graph = build_agent_graph(
        ScriptedChat(script=[tool_msg(("deploy", {"target": "qa"}))]), registry,
        limits=limits, checkpointer=MemorySaver(), system_prompt="x",
    )
    paused = AgentService(graph, limits).run("deploy")
    assert "PREVIEW UNAVAILABLE" in paused.pending_approval["calls"][0]["preview"]
```

* **Append to `tests/unit/test_tools_registry.py`:**

```python
def test_preview_is_validated_redacted_and_optional(db):
    reg = ToolRegistry()
    reg.register(ToolSpec(
        "echo", "Echo.", EchoArgs, lambda a: {}, Risk.WRITE,
        preview=lambda a: f"would echo {a.text} token=abc123"))
    out = reg.preview("echo", {"text": "hi"})
    assert out.startswith("would echo hi") and "abc123" not in out
    assert reg.preview("echo", {}) is None
    assert reg.preview("nope", {}) is None
    assert reg.preview("echo", {"text": "hi"}, allowed=set()) is None
    assert make_registry().preview("echo", {"text": "x"}) is None


def test_change_rejections_keep_code_retryability_and_hint(db):
    from qa_platform.core.errors import ChangeRejectedError

    def handler(_args):
        raise ChangeRejectedError("static_check_failed", "bad file", True, "fix it")

    error = make_registry(handler).call("echo", {"text": "a"}).error
    assert (error.code, error.retryable, error.hint) == ("static_check_failed", True, "fix it")
```

* **Append to `tests/unit/test_mcp_server.py`:**

```python
def test_write_tools_are_hidden_from_mcp_unless_enabled():
    reg = make_registry()
    reg.register(ToolSpec("save", "Saves.", NoArgs, lambda a: {}, Risk.WRITE))
    assert "save" not in resolve_allowed(reg, [], False)
    assert "save" in resolve_allowed(reg, [], False, allow_write=True)
    with pytest.raises(ConfigurationError, match="write risk"):
        resolve_allowed(reg, ["save"], False)
```

* **Append to `tests/unit/test_execution_workspace.py`:**

```python
@pytest.mark.parametrize("path", ["tests/conftest.py", "tests/ui/conftest.py"])
def test_conftest_files_are_never_writable(path):
    with pytest.raises(ExecutionError):
        check_writable(path)


@pytest.mark.parametrize("path", ["tests/ui/test_x.py", "framework", "config/environments/qa.yaml",
                                  "pytest.ini", ""])
def test_readable_paths(path):
    from qa_platform.execution.workspace import check_readable

    assert check_readable(path) == path


@pytest.mark.parametrize("path", [".env", ".git/config", "../x", "/etc/passwd", ".gitignore",
                                  "tests/key.pem"])
def test_unreadable_paths(path):
    from qa_platform.execution.workspace import check_readable

    with pytest.raises(ExecutionError):
        check_readable(path)
```

* **`tests/unit/test_changes_checks.py`:**

```python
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
```

* **`tests/unit/test_changes_service.py`:**

```python
import shutil

import pytest

from qa_platform.core.errors import ChangeRejectedError, ExecutionError
from qa_platform.execution.changes import API_TEST_FILE, ChangeService
from qa_platform.execution.checks import FileChange

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(shutil.which("git") is None, reason="git not installed"),
]
NEW_TEST = "import pytest\n\n\n@pytest.mark.smoke\ndef test_generated():\n    assert 1 + 1 == 2\n"
BAD_TEST = "import pytest\n\n\n@pytest.mark.smoke\ndef test_bad():\n    assert 1 == 2, 'nope'\n"
PATH = "tests/ui/test_generated.py"


@pytest.fixture
def changes(exec_service, tmp_path):
    return ChangeService(exec_service, tmp_path / "proposals")


def draft(changes, content=NEW_TEST, path=PATH, **kwargs):
    return changes.draft("Add generated test", [FileChange(path, content)], **kwargs)


def test_draft_validates_in_a_sandbox_and_leaves_the_repo_untouched(changes, target_repo):
    result = draft(changes)
    assert result["validation"]["status"] == "passed"
    assert result["validation"]["total"] == 1
    assert result["files"][0] == {"path": PATH, "new": True, "added": 6, "removed": 0}
    assert not (target_repo / PATH).exists()
    assert changes.workspaces._git("branch", "--list", "qa-agent/*") == ""


def test_failing_tests_block_apply(changes):
    result = draft(changes, BAD_TEST, path="tests/ui/test_bad.py")
    assert result["validation"]["status"] == "failed"
    assert "Fix the files" in result["next_step"]
    with pytest.raises(ChangeRejectedError) as exc:
        changes.apply(result["proposal_id"])
    assert exc.value.code == "validation_not_passed"


def test_static_problems_are_retryable_and_store_nothing(changes, tmp_path):
    with pytest.raises(ChangeRejectedError) as exc:
        draft(changes, "import subprocess\n")
    assert exc.value.code == "static_check_failed" and exc.value.retryable
    assert not (tmp_path / "proposals").exists()


def test_a_change_identical_to_the_repo_is_rejected(changes, target_repo):
    same = (target_repo / "tests/ui/test_envcheck.py").read_text()
    with pytest.raises(ChangeRejectedError) as exc:
        draft(changes, same, path="tests/ui/test_envcheck.py")
    assert exc.value.code == "no_changes"


def test_modifying_a_file_shows_a_diff_and_runs_the_named_tests(changes, target_repo):
    path = "tests/ui/test_login.py"
    new = (target_repo / path).read_text().replace(
        "assert 1 == 2, 'expected 1 but was 2'", "assert 1 == 1")
    result = draft(changes, new, path=path, node_ids=(f"{path}::test_always_fails",))
    assert result["validation"]["status"] == "passed"
    assert result["files"][0]["new"] is False
    assert (result["files"][0]["added"], result["files"][0]["removed"]) == (1, 1)


def test_data_only_changes_are_marked_skipped(changes):
    result = draft(changes, "[]", path="test_data/other/data.json")
    assert result["validation"]["status"] == "skipped"
    assert "node_ids" in result["validation"]["reason"]


def test_api_data_changes_are_validated_without_the_model_asking(changes, monkeypatch):
    seen = {}
    real = changes.execution.run_tests

    def spy(spec, overlay=None):
        seen["spec"] = spec
        return real(spec, overlay)

    monkeypatch.setattr(changes.execution, "run_tests", spy)
    draft(changes, "[]", path="test_data/api/get_post/cases.json")
    assert seen["spec"].node_ids == (API_TEST_FILE,) and seen["spec"].keyword == "get_post"


def test_a_skipped_test_does_not_count_as_validated(changes):
    code = ("import pytest\n\n\n@pytest.mark.smoke\n@pytest.mark.skip(reason='x')\n"
            "def test_s():\n    assert True\n")
    result = draft(changes, code, path="tests/ui/test_skipped.py")
    assert result["validation"]["status"] == "no_tests"
    assert any("skip" in w for w in result["warnings"])
    with pytest.raises(ChangeRejectedError):
        changes.apply(result["proposal_id"])


def test_apply_creates_a_branch_and_never_touches_the_working_copy(changes):
    git = changes.workspaces._git
    pid = draft(changes)["proposal_id"]
    head = git("rev-parse", "HEAD")

    out = changes.apply(pid)

    assert out["branch"].startswith("qa-agent/add-generated-test-")
    assert git("rev-parse", "HEAD") == head
    assert git("status", "--porcelain") == ""
    assert git("show", f"{out['branch']}:{PATH}") == NEW_TEST.strip()
    assert git("log", "-1", "--format=%an", out["branch"]) == "qa-agent"
    assert not any(changes.workspaces.root.iterdir())          # checkout removed
    with pytest.raises(ChangeRejectedError) as exc:
        changes.apply(pid)
    assert exc.value.code == "already_applied"


def test_unknown_and_malformed_proposal_ids(changes):
    with pytest.raises(ChangeRejectedError) as exc:
        changes.apply("a" * 32)
    assert exc.value.code == "not_found"
    with pytest.raises(ChangeRejectedError) as exc:
        changes.apply("../../etc")
    assert exc.value.code == "invalid_arguments"


def test_preview_is_what_a_human_needs_to_decide(changes):
    text = changes.preview(draft(changes)["proposal_id"])
    for expected in ("Add generated test", "PASSED: 1 of 1", "qa-agent/", "+def test_generated"):
        assert expected in text


def test_browse_files_folders_and_the_root(changes):
    f = changes.browse("tests/ui/test_login.py")
    assert f["type"] == "file" and "def test_valid_login" in f["content"]
    assert f["next_start_line"] is None
    assert changes.browse("tests/ui/test_login.py", start_line=3)["start_line"] == 3
    assert "tests/ui/test_login.py" in changes.browse("tests/ui")["files"]
    root = changes.browse("")
    assert "tests/ui/test_login.py" in root["files"] and ".gitignore" not in root["files"]


def test_browse_refuses_secrets_escapes_and_missing_files(changes):
    for bad in (".env", ".git/config", "../x", ".gitignore"):
        with pytest.raises(ExecutionError):
            changes.browse(bad)
    with pytest.raises(ChangeRejectedError) as exc:
        changes.browse("tests/ui/nope.py")
    assert exc.value.code == "not_found"
```

---

## 7. Verify

```bash
ruff check src tests --fix && ruff format src tests
ruff check src tests
pytest -m unit
```

Run CLI layer validation bottom-up[cite: 8]:

```bash
# 1. Read tools
python -m qa_platform.cli call-tool browse_repo --args '{"path": "framework/pages"}'
python -m qa_platform.cli call-tool browse_repo --args '{"path": "tests/ui/test_login.py"}'
python -m qa_platform.cli call-tool browse_repo --args '{"path": ".env"}'          # refused

# 2. Draft by hand (what the agent will do), then inspect the proposal
python -m qa_platform.cli call-tool draft_change --args '{
  "title": "Add empty username login test",
  "files": [{"path": "tests/ui/test_login_empty_username.py", "content":
    "import pytest\n\n\n@pytest.mark.regression\ndef test_empty_username_error(login_page):\n    login_page.open().login(\"\", \"x\")\n    login_page.expect_error_contains(\"Username is required\")\n"}],
  "env": "qa"}'
python -m qa_platform.cli proposal <proposal_id>

# 3. Static checks reject bad input with a message the model can act on
python -m qa_platform.cli call-tool draft_change --args '{"title": "Bad change here",
  "files": [{"path": ".github/workflows/ci.yml", "content": "x: 1"}]}'

# 4. The agent, with the approval gate
python -m qa_platform.cli agent --skill generate_tests \
  "Write an automated test for TC-LOGIN-005 (empty username)"
```

Checkpoint[cite: 8]:

```bash
make lint && make test
git add . && git commit -m "Phase 7: skills, controlled changes, approval previews"
```

---

## 8. Using a stronger model

Writing a whole file inside a JSON tool call is hard for small models[cite: 8]. Your gateway already supports this with no code change[cite: 8]. Any OpenAI-compatible endpoint works: a bigger local model via vLLM or LM Studio, or a paid API[cite: 8].

```bash
pip install -e ".[openai-compatible]"
QAP_LLM_PROVIDER=openai_compatible
QAP_OPENAI_COMPATIBLE_BASE_URL=<the provider's OpenAI-style base URL>
QAP_OPENAI_COMPATIBLE_API_KEY=<key>
QAP_LLM_MODEL=<a model that supports tool calling>
```

Check the provider's current model list and pricing yourself, because both change often[cite: 8]. Keep `QAP_JUDGE_*` separate so evaluation can use a different model from the agent[cite: 8].

---

## 9. Interview notes for Phase 7

* **"How do you let an agent modify code safely?"**  
  In layers[cite: 8]. A path allowlist (tests, framework and data only, no fixtures, CI or secrets)[cite: 8]. AST checks on content[cite: 8]. The change is drafted and validated in a throwaway worktree, so the repo isn't touched[cite: 8]. A human reviews a diff with the validation verdict[cite: 8]. Only then does it become a local branch with one commit[cite: 8]. Nothing is pushed or merged[cite: 8].

* **"Why draft and apply instead of a write tool?"**  
  Approval is only meaningful when the reviewer sees the real diff and proof that it works[cite: 8]. Splitting the two means the write-risk action is small, atomic and already tested[cite: 8].

* **"How do you stop the approval from being bypassed?"**  
  Approval lives in the agent graph[cite: 8]. Other doors are closed on purpose: write tools are hidden from MCP unless explicitly enabled, `apply_change` refuses unvalidated proposals, an atomic marker prevents applying twice, and the registry re-checks paths at apply time[cite: 8].

* **"What does apply_change verify that the model could lie about?"**  
  Everything[cite: 8]. The status comes from a real test run recorded in the proposal, not from the model's claim[cite: 8]. The files applied are the stored, checked files, not whatever the model says now[cite: 8].

* **"What is a skill?"**  
  A versioned playbook for a recurring task, injected into the system prompt, with the same tools, budgets and approval[cite: 8]. Reviewing a prompt in git is cheaper than maintaining another agent[cite: 8].

* **"How do you handle secrets in generated code?"**  
  Test data uses `{env:NAME}` placeholders, `.env*` is unwritable and unreadable, and traces and tool output are redacted[cite: 8]. Browsed content can show masked secret-looking lines, which is a known trade-off[cite: 8].

* **"How would you evaluate this?"**  
  Phase 8 scores generated tests on: did static checks pass first time, did validation pass, how many drafts were needed, did the test cover the cited requirement, did the agent respect "never apply a failing change"[cite: 8].

* **"What would you add for production?"**  
  Open the branch as a PR through the Git provider API with a service account, run the full CI on it, require a second reviewer, and run the validation step in a container instead of a worktree[cite: 8].

---

## 10. Known limits

* **Static checks are guardrails, not sandboxes:** The static check is a guardrail, not a sandbox[cite: 8]. Validation tests run as your OS user in a worktree[cite: 8]. Containers are the next level[cite: 8].
* **Explicit node_ids dependency:** Validation covers what you name[cite: 8]. A new UI test is auto-validated, but a data-only change is skipped unless the model passes `node_ids`[cite: 8]. The preview says so in capitals[cite: 8].
* **No repo grep tool:** No search tool[cite: 8]. `browse_repo` lists and reads, but cannot grep, so refactors rely on the model browsing likely folders[cite: 8]. A bounded `search_repo` is a natural next tool[cite: 8].
* **Base commit staleness:** Stale base[cite: 8]. A proposal branches from the commit at draft time[cite: 8]. If your main branch moved, you merge or rebase as usual[cite: 8].
* **Git hook execution:** Git hooks run on the agent's commit (your repo's own pre-commit hooks), so a failing hook rejects the apply[cite: 8].
* **Global budget caps:** One agent step budget for all skills[cite: 8]. Skills may need the larger limits in the `.env` block above[cite: 8].
* **Shared tool allowlist:** Tool allowlist per skill isn't enforced[cite: 8]. Skills share one tool set[cite: 8]. Narrowing per skill is easy to add through the state, but costs a more complex graph[cite: 8].
* **No proposal garbage collection:** No automatic cleanup of old proposals or `qa-agent/*` branches yet[cite: 8].

---

## Your tasks

1. **Test Verification:** Get `make lint && make test` green, including the edited existing tests[cite: 8].
2. **Draft & Proposal Verification:** Run the manual `draft_change` flow and read the proposal with `proposal <id>`[cite: 8]. Confirm your repo stayed clean[cite: 8].
3. **Generate Tests Evaluation:** Run `agent --skill generate_tests` on three different requirements[cite: 8]. For each, record: tool sequence, number of drafts, validation result, whether the test actually covers the requirement, and whether you would merge it[cite: 8]. This is your first generated-test evaluation set[cite: 8].
4. **API Case Expansion:** Run `agent --skill add_api_cases "Add a negative case for get_post with id 0 expecting 404"` and check whether the model guessed a field that doesn't exist[cite: 8].