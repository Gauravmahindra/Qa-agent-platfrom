"""The learning workflow: review -> stage -> check -> release (and rollback)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from qa_platform.core.errors import LearningError
from qa_platform.evaluation.datasets import RagCase, parse_rag
from qa_platform.learning import artifacts
from qa_platform.learning.check import Builder, CheckReport, run_comparison
from qa_platform.learning.context import describe_feedback
from qa_platform.storage import repository as repo
from qa_platform.storage.models import FeedbackRecord, LearningItemRecord, RunRecord

HEX = re.compile(r"^[a-f0-9]{4,32}$")
PROPOSAL_ID = re.compile(r"^[a-f0-9]{32}$")
EXAMPLE_ROOTS = ("tests/", "test_data/", "framework/")
MAX_EXAMPLE_CHARS = 6000
LIVE = ("staged", "released")


class LearningService:
    def __init__(
        self,
        *,
        knowledge_dir: Path,
        regression_file: Path,
        proposals_dir: Path,
        reingest: Callable[[], None],
        skills: Sequence[str] = (),
    ) -> None:
        self.knowledge_dir = knowledge_dir
        self.regression_file = regression_file
        self.proposals_dir = proposals_dir
        self.reingest = reingest
        self.skills = tuple(skills)

    # ------------------------------------------------------------------ lookup
    def _feedback(self, prefix: str) -> FeedbackRecord:
        if not HEX.match(prefix):
            raise LearningError("a feedback id is 4-32 hex characters")
        fb = repo.get_feedback(prefix)
        if fb is None:
            raise LearningError(f"No feedback starting with '{prefix}'")
        return fb

    def _item(self, prefix: str) -> LearningItemRecord:
        if not HEX.match(prefix):
            raise LearningError("an item id is 4-32 hex characters")
        item = repo.get_learning_item(prefix)
        if item is None:
            raise LearningError(f"No learning item starting with '{prefix}'")
        return item

    def describe(self, prefix: str) -> dict[str, Any]:
        return describe_feedback(self._feedback(prefix))

    def review(self, prefix: str, approve: bool) -> FeedbackRecord:
        fb = self._feedback(prefix)
        if fb.review_status != "pending":
            raise LearningError(f"this feedback is already {fb.review_status}")
        repo.review_feedback(fb.id, approve)
        return self._feedback(fb.id)

    # ----------------------------------------------------------------- staging
    def stage(
        self,
        prefix: str,
        *,
        knowledge: bool = False,
        regression: bool = False,
        example: bool = False,
        skill: str | None = None,
        must_include: list[list[str]] | None = None,
        expect: str = "answer",
        source: str | None = None,
        contains: str | None = None,
        forbid: tuple[str, ...] = (),
    ) -> list[str]:
        if not (knowledge or regression or example):
            raise LearningError("choose at least one of: knowledge, regression, example")
        fb = self._feedback(prefix)
        if fb.review_status != "approved":
            raise LearningError("approve the feedback first: learn review <id> --approve")
        run = repo.get_run(fb.run_id)
        if run is None:
            raise LearningError("the run behind this feedback no longer exists")
        taken = {i.action for i in repo.list_learning_items(feedback_id=fb.id) if i.status in LIVE}
        wanted = {
            a
            for a, on in (
                ("knowledge", knowledge),
                ("regression", regression),
                ("example", example),
            )
            if on
        }
        if wanted & taken:
            msg = f"already staged or released for this feedback: {sorted(wanted & taken)}"
            raise LearningError(msg)

        new: list[tuple[str, dict[str, Any]]] = []
        doc_path = doc_marker = None
        if knowledge:
            question = self._question(run)
            if fb.rating != "correct" or not fb.correction:
                raise LearningError("a knowledge fix needs rating 'correct' with a correction")
            doc_path, text = artifacts.knowledge_doc(fb.id, question, fb.correction)
            doc_marker = f"LEARNED-{fb.id[:12]}"
            new.append(("knowledge", {"path": doc_path, "text": text, "question": question}))
        if regression:
            question = self._question(run)
            if expect == "abstain":
                row = artifacts.regression_row(fb.id, question, expect="abstain", forbid=forbid)
                needs_rag = True
            else:
                row = artifacts.regression_row(
                    fb.id,
                    question,
                    source=doc_path or source,
                    contains=doc_marker or contains,
                    reference=fb.correction,
                    must_include=must_include,
                )
                needs_rag = bool(must_include)
            parse_rag(row)  # same validation the eval suite uses
            new.append(("regression", {"row": row, "needs_rag": needs_rag}))
        if example:
            new.append(("example", self._example_payload(fb, run, skill)))
        return [repo.create_learning_item(fb.id, action, payload) for action, payload in new]

    @staticmethod
    def _question(run: RunRecord) -> str:
        if run.kind != "rag_query":
            raise LearningError("this lesson needs feedback on a rag_query run")
        question = (run.input or {}).get("question")
        if not question:
            raise LearningError("the run has no recorded question")
        return str(question)

    def _example_payload(
        self, fb: FeedbackRecord, run: RunRecord, skill: str | None
    ) -> dict[str, Any]:
        if skill not in self.skills:
            raise LearningError(f"--skill must be one of {list(self.skills)}")
        if run.kind != "agent_task" or fb.rating != "accept":
            raise LearningError("examples come from 'accept' feedback on an agent_task run")
        task = (run.input or {}).get("task")
        if not task:
            raise LearningError("this run has no task text (give feedback on the first run)")
        proposal_id = None
        for sp in reversed(repo.get_spans(run.id)):
            if (
                sp.kind == "tool"
                and sp.name == "draft_change"
                and isinstance(sp.output, dict)
                and PROPOSAL_ID.match(str(sp.output.get("proposal_id", "")))
            ):
                proposal_id = sp.output["proposal_id"]
                break
        if proposal_id is None:
            raise LearningError("no draft_change result was found in this run")
        path = self.proposals_dir / proposal_id / "proposal.json"
        if not path.is_file():
            raise LearningError(f"proposal {proposal_id} is not on disk")
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("validation", {}).get("status") != "passed":
            raise LearningError("only proposals whose validation passed can become examples")
        files: dict[str, str] = data.get("files", {})
        if not files or sum(len(c) for c in files.values()) > MAX_EXAMPLE_CHARS:
            raise LearningError(f"an example needs 1+ files and at most {MAX_EXAMPLE_CHARS} chars")
        for name, content in files.items():
            if not name.startswith(EXAMPLE_ROOTS) or artifacts.has_secret(content):
                raise LearningError(f"{name} cannot be used as an example")
        return {"skill": skill, "task": str(task), "proposal": proposal_id, "files": files}

    def unstage(self, prefix: str) -> None:
        item = self._item(prefix)
        if item.status != "staged":
            raise LearningError("only staged items can be unstaged")
        repo.update_learning_item(item.id, "discarded")

    def staged(self) -> list[LearningItemRecord]:
        return sorted(repo.list_learning_items(status="staged"), key=lambda i: i.id)

    def staged_docs(self) -> dict[str, str]:
        return {
            i.payload["path"]: i.payload["text"] for i in self.staged() if i.action == "knowledge"
        }

    def staged_rows(self) -> list[dict[str, Any]]:
        return [i.payload["row"] for i in self.staged() if i.action == "regression"]

    def staged_hash(self) -> str:
        data = [[i.id, i.action, i.payload] for i in self.staged()]
        raw = json.dumps(data, sort_keys=True, default=str).encode()
        return hashlib.sha256(raw).hexdigest()[:32]

    # ------------------------------------------------------------------- check
    def check(
        self,
        builder: Builder,
        *,
        golden: Sequence[RagCase],
        existing: Sequence[RagCase],
        with_rag: bool,
        tolerance: float,
    ) -> CheckReport:
        if not self.staged():
            raise LearningError("nothing is staged")
        staged = [parse_rag(r) for r in self.staged_rows()]
        report = run_comparison(
            builder,
            golden=golden,
            existing=existing,
            staged=staged,
            with_rag=with_rag,
            tolerance=tolerance,
        )
        repo.save_check(self.staged_hash(), report.passed, with_rag, report.to_dict())
        return report

    # ----------------------------------------------------------------- release
    def _require_check(self, items: list[LearningItemRecord]) -> None:
        if not any(i.action in ("knowledge", "regression") for i in items):
            return  # examples are inert until fewshot_k > 0
        check = repo.latest_check(self.staged_hash())
        if check is None:
            raise LearningError("run 'learn check' on exactly this staged set first")
        if not check.passed:
            raise LearningError("the last check FAILED: fix the cause or unstage, then re-check")
        needs_llm = any(i.payload.get("needs_rag") for i in items if i.action == "regression")
        if needs_llm and not check.with_rag:
            raise LearningError("this set has rows that need an LLM check: learn check --with-rag")

    def _safe_target(self, rel: str) -> Path:
        root = self.knowledge_dir.resolve()
        target = (root / rel).resolve()
        if root not in target.parents:
            raise LearningError(f"path escapes the knowledge directory: {rel}")
        return target

    def _read_rows(self) -> list[dict[str, Any]]:
        if not self.regression_file.is_file():
            return []
        try:
            return [
                json.loads(line)
                for line in self.regression_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except ValueError as exc:
            raise LearningError(f"{self.regression_file.name} is not valid JSONL: {exc}") from None

    def _append_rows(self, rows: list[dict[str, Any]]) -> None:
        known = {r.get("id") for r in self._read_rows()}
        duplicates = [r["id"] for r in rows if r["id"] in known]
        if duplicates:
            raise LearningError(f"regression row(s) already exist: {duplicates}")
        self.regression_file.parent.mkdir(parents=True, exist_ok=True)
        lead = ""
        if (
            self.regression_file.is_file()
            and self.regression_file.stat().st_size
            and not self.regression_file.read_text(encoding="utf-8").endswith("\n")
        ):
            lead = "\n"
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        with self.regression_file.open("a", encoding="utf-8") as fh:
            fh.write(lead + text)

    def _remove_row(self, row_id: str) -> None:
        kept = [r for r in self._read_rows() if r.get("id") != row_id]
        if not kept:
            self.regression_file.unlink(missing_ok=True)
            return
        self.regression_file.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8"
        )

    def release(self) -> dict[str, Any]:
        items = self.staged()
        if not items:
            raise LearningError("nothing is staged")
        self._require_check(items)
        docs = [i for i in items if i.action == "knowledge"]
        rows = [i for i in items if i.action == "regression"]
        written: list[Path] = []
        try:
            for item in docs:
                target = self._safe_target(item.payload["path"])
                if target.exists():
                    raise LearningError(f"{item.payload['path']} already exists")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(item.payload["text"], encoding="utf-8")
                written.append(target)
            if rows:
                self._append_rows([i.payload["row"] for i in rows])
        except Exception:
            for path in written:
                path.unlink(missing_ok=True)
            raise
        for item in items:
            repo.update_learning_item(item.id, "released")
        if docs:
            self.reingest()  # if this fails, re-run: cli ingest
        return {
            "knowledge": [i.payload["path"] for i in docs],
            "rows": [i.payload["row"]["id"] for i in rows],
            "examples": sum(1 for i in items if i.action == "example"),
        }

    def rollback(self, prefix: str) -> str:
        item = self._item(prefix)
        if item.status != "released":
            raise LearningError("only released items can be rolled back (staged: use unstage)")
        if item.action == "knowledge":
            self._safe_target(item.payload["path"]).unlink(missing_ok=True)
        elif item.action == "regression":
            self._remove_row(item.payload["row"]["id"])
        repo.update_learning_item(item.id, "rolled_back")
        if item.action == "knowledge":
            self.reingest()
        return item.action
