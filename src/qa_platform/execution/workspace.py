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

# First character must be alphanumeric: a ref like "--upload-pack=x" would be an option.
REF_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/~^@{}\-]{0,199}$")
BRANCH_PATTERN = re.compile(r"^qa-agent/[A-Za-z0-9._-]{1,80}$")

# fnmatch's * also matches "/", so "tests/*" covers everything below tests/.
DEFAULT_WRITABLE = ("tests/*", "framework/*", "test_data/*")
DENIED_PARTS = frozenset({".git", ".github"})
DENIED_SUFFIXES = frozenset({".pem", ".key"})

DEFAULT_WRITABLE = ("tests/*", "framework/*", "test_data/*")
READABLE = (
    "tests/*",
    "framework/*",
    "test_data/*",
    "config/*",
    "conftest.py",
    "pytest.ini",
    "README.md",
    "requirements.txt",
    "Makefile",
)
READABLE_SUFFIXES = frozenset({".py", ".json", ".yaml", ".yml", ".md", ".txt", ".ini", ".cfg"})
DENIED_PARTS = frozenset({".git", ".github"})
DENIED_NAMES = frozenset({"conftest.py"})  # shared fixtures need a human author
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


def _git_label(args: tuple[str, ...]) -> str:
    """The git subcommand, skipping '-c name=value' pairs and other options."""
    it = iter(args)
    for arg in it:
        if arg == "-c":
            next(it, None)
            continue
        if not arg.startswith("-"):
            return arg
    return args[0]


@dataclass(frozen=True)
class Workspace:
    id: str
    path: Path
    ref: str
    commit: str
    branch: str | None = None

    def resolve(self, rel_path: str) -> Path:
        """Resolves a path and refuses anything (including symlinks) outside the workspace."""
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

    def _git(self, *args: str, cwd: Path | None = None, strip: bool = True) -> str:
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        label = _git_label(args)
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=cwd or self.repo,
                env=env,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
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
            "-c",
            "user.name=qa-agent",
            "-c",
            "user.email=qa-agent@localhost",
            "-c",
            "core.hooksPath=/dev/null",  # the repo's own hooks must not run
            "-c",
            "commit.gpgsign=false",  # signing could wait for a passphrase
            "commit",
            "-q",
            "-m",
            message,
            cwd=ws.path,
        )
        return self._git("rev-parse", "HEAD", cwd=ws.path)

    def ensure_repo(self) -> None:
        if not self.repo.is_dir():
            raise ExecutionError(f"Target repo not found: {self.repo}")
        self._git("rev-parse", "--is-inside-work-tree")

    def is_dirty(self) -> bool:
        """True when uncommitted or untracked files exist (ignored files do not count)."""
        return bool(self._git("status", "--porcelain"))

    def create(self, ref: str | None = None, branch: str | None = None) -> Workspace:
        commit = self.resolve_commit(ref)  # defaults to HEAD and validates the ref
        ws_id = new_id()
        path = self.root / ws_id
        self.root.mkdir(parents=True, exist_ok=True)
        if branch:
            if not BRANCH_PATTERN.match(branch):
                raise ExecutionError(f"Branch must look like qa-agent/<name>, got {branch!r}")
            self._git("worktree", "add", "-b", branch, str(path), commit)
        else:
            self._git("worktree", "add", "--detach", str(path), commit)
        return Workspace(ws_id, path, ref or "HEAD", commit, branch)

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
