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


def check_writable(rel_path: str, allow: tuple[str, ...] = DEFAULT_WRITABLE) -> str:
    """Returns the normalised path, or raises. Used before the agent writes any file."""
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

    def _git(self, *args: str, cwd: Path | None = None) -> str:
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=cwd or self.repo,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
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
        """True when uncommitted or untracked files exist (ignored files do not count)."""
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
