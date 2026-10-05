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
    return "".join(
        difflib.unified_diff(
            before,
            new.splitlines(keepends=True),
            fromfile="/dev/null" if old is None else f"a/{path}",
            tofile=f"b/{path}",
        )
    )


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
        self,
        execution: ExecutionService,
        proposals_dir: Path,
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
                "not_found",
                f"{rel} does not exist at commit {commit[:8]}.",
                hint="Browse the parent folder to see what exists.",
            )
        if kind == "tree":
            files = [f for f in self.workspaces.list_files(commit, rel) if _readable(f)]
            return {
                "type": "directory",
                "path": rel or ".",
                "count": len(files),
                "files": files[:MAX_LIST],
                "truncated": len(files) > MAX_LIST,
            }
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
        return {
            "type": "file",
            "path": rel,
            "commit": commit[:8],
            "start_line": start,
            "end_line": end,
            "total_lines": len(lines),
            "content": "\n".join(chunk),
            "next_start_line": end + 1 if end < len(lines) else None,
        }

    # ----------------------------------------------------------------- draft
    def draft(
        self,
        title: str,
        files: list[FileChange],
        *,
        node_ids: tuple[str, ...] = (),
        keyword: str | None = None,
        env: str | None = None,
        ref: str | None = None,
    ) -> dict[str, Any]:
        title = " ".join(title.split())
        if not 5 <= len(title) <= 80 or not title.isprintable():
            raise ChangeRejectedError(
                "invalid_arguments",
                "title must be 5-80 printable characters",
                True,
            )
        commit = self.workspaces.resolve_commit(ref or self.execution.default_ref)
        report = static_check(files, self.allow)
        if report.errors:
            raise ChangeRejectedError(
                "static_check_failed",
                "; ".join(report.errors)[:900],
                True,
                "Fix the listed problems and call draft_change again.",
            )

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
            "id": pid,
            "title": title,
            "base_commit": commit,
            "created_at": datetime.now(UTC).isoformat(),
            "files": changed,
            "stats": stats,
            "warnings": report.warnings,
            "validation": validation,
            "diff": "\n".join(diffs),
        }
        folder = self.dir / pid
        folder.mkdir(parents=True)
        (folder / "proposal.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        (folder / "diff.patch").write_text(data["diff"], encoding="utf-8")
        ok = validation["status"] in PASSING
        return {
            "proposal_id": pid,
            "title": title,
            "base_commit": commit[:8],
            "files": stats,
            "warnings": report.warnings[:10],
            "validation": validation,
            "next_step": (
                "Call apply_change with this proposal_id. A human reviews the diff first."
                if ok
                else "Validation did not pass. Fix the files and call draft_change again. "
                "Use get_run_result with validation.run_id for details."
            ),
        }

    def _validate(
        self,
        changed: dict[str, str],
        node_ids: tuple[str, ...],
        keyword: str | None,
        env: str | None,
        commit: str,
    ) -> dict[str, Any]:
        picks = list(node_ids) or [
            p
            for p in changed
            if p.startswith("tests/")
            and p.endswith(".py")
            and PurePosixPath(p).name.startswith("test_")
        ]

        if not picks:
            apis = sorted({m.group(1) for p in changed if (m := _API_DATA.match(p))})
            if len(apis) == 1:  # one API changed: run its cases
                picks = [API_TEST_FILE]
                keyword = keyword or apis[0]
        if not picks:
            return {
                "status": "skipped",
                "reason": "No tests to run. Pass node_ids to validate this change.",
            }
        spec = RunSpec(
            target="all", suite="all", env=env, node_ids=tuple(picks), keyword=keyword, ref=commit
        )
        result = self.execution.run_tests(spec, overlay=changed)
        status, note = result.status, result.note
        if status == "passed" and result.passed == 0:
            status = "no_tests"  # everything was skipped: nothing was verified
            note = "Every selected test was skipped, so nothing was verified."
        return {
            "status": status,
            "run_id": result.run_id,
            "total": result.total,
            "passed": result.passed,
            "failed": result.failed,
            "errors": result.errors,
            "failures": [
                {"test": c.nodeid, "message": c.message[:200]}
                for c in result.cases
                if c.status in ("failed", "error")
            ][:5],
            "note": note,
        }

    # --------------------------------------------------------- preview, apply
    def _load(self, proposal_id: str) -> dict[str, Any]:
        if not _ID.match(proposal_id):
            raise ChangeRejectedError(
                "invalid_arguments", "proposal_id must be 32 hex characters", True
            )
        path = self.dir / proposal_id / "proposal.json"
        if not path.exists():
            raise ChangeRejectedError(
                "not_found",
                f"No proposal {proposal_id}.",
                hint="Use the proposal_id returned by draft_change.",
            )
        return json.loads(path.read_text(encoding="utf-8"))

    def preview(self, proposal_id: str) -> str:
        """What a human reads before approving apply_change."""
        d = self._load(proposal_id)
        v = d["validation"]
        verdict = (
            "SKIPPED: no tests were run"
            if v["status"] == "skipped"
            else f"{v['status'].upper()}: {v['passed']} of {v['total']} passed"
        )
        lines = [
            f"Change: {d['title']}",
            f"Creates branch {branch_for(d['title'], proposal_id)} from commit "
            f"{d['base_commit'][:8]}. Nothing is pushed or merged.",
            f"Validation: {verdict}",
        ]
        lines += [
            f"  {s['path']} ({'new' if s['new'] else 'modified'}, +{s['added']} -{s['removed']})"
            for s in d["stats"]
        ]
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
                "validation_not_passed",
                f"Validation status is '{status}'. Refusing to apply.",
                False,
                "Draft a corrected change first.",
            )
        folder = self.dir / proposal_id
        marker = folder / "applied.json"
        try:  # atomic: only one apply can win
            os.close(os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            raise ChangeRejectedError(
                "already_applied",
                "This proposal was already applied.",
                False,
                "Draft a new change if more edits are needed.",
            ) from None

        branch = branch_for(d["title"], proposal_id)
        message = (
            f"{d['title']}\n\nProposed by the QA agent. Proposal {proposal_id}. "
            f"Validation: {status}."
        )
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
        self.workspaces.remove(ws)  # the BRANCH stays, the checkout goes
        marker.write_text(json.dumps({"branch": branch, "commit": commit}), encoding="utf-8")
        log.info("change_applied", branch=branch, commit=commit[:8], files=len(paths))
        return {
            "branch": branch,
            "commit": commit[:8],
            "files": paths,
            "review": f"git diff {d['base_commit'][:8]}...{branch}",
            "note": "Local branch only. Nothing was pushed or merged. A human must review it.",
        }
