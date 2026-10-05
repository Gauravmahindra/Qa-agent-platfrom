"""The QA tool catalogue: args schema + handler + risk + a description written for a model."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from qa_platform.core.errors import ConfigurationError
from qa_platform.execution.changes import ChangeService
from qa_platform.execution.checks import FileChange
from qa_platform.execution.models import RunSpec
from qa_platform.execution.service import ExecutionService
from qa_platform.knowledge.rag import RagService
from qa_platform.knowledge.retriever import HybridRetriever
from qa_platform.tools.base import Risk, ToolArgs, ToolFailure, ToolSpec
from qa_platform.tools.registry import ToolRegistry

MAX_FAILURES = 20
MAX_LISTED_TESTS = 50
MAX_FILES = 40
PASSAGE_CHARS = 700


def _no_changes() -> ChangeService:
    raise ConfigurationError("Change tools are not configured.")


@dataclass(frozen=True)
class Services:
    """Callables, not objects: nothing heavy (Qdrant, git) is built until a tool needs it."""

    execution: Callable[[], ExecutionService]
    retriever: Callable[[], HybridRetriever]
    rag: Callable[[], RagService]
    changes: Callable[[], ChangeService] = _no_changes


# ------------------------------------------------------------------ argument schemas
class SearchKnowledgeArgs(ToolArgs):
    query: str = Field(
        min_length=2,
        max_length=500,
        description=(
            "What to look for: natural language, or an exact ID like TC-LOGIN-004 / REQ-CART-001."
        ),
    )
    top_k: int = Field(5, ge=1, le=10, description="How many passages to return.")
    source_type: str | None = Field(
        None,
        pattern=r"^[a-z0-9_-]{1,40}$",
        description=("Optional filter by document kind: requirements, testcases or framework."),
    )


class AskKnowledgeArgs(ToolArgs):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(5, ge=1, le=10)
    source_type: str | None = Field(None, pattern=r"^[a-z0-9_-]{1,40}$")


class ListTestsArgs(ToolArgs):
    target: Literal["ui", "api", "all"] = Field("all", description="Which test area.")
    suite: Literal["smoke", "regression", "login", "all"] = Field(
        "all", description="Marker to select by."
    )
    keyword: str | None = Field(None, max_length=120, description="pytest -k expression.")
    ref: str | None = Field(None, max_length=200, description="Git ref. Default: configured.")


class RunTestsArgs(ToolArgs):
    target: Literal["ui", "api", "all"] = Field("ui", description="ui, api or all.")
    suite: Literal["smoke", "regression", "login", "all"] = Field(
        "smoke", description="Marker to select by."
    )
    env: str | None = Field(
        None,
        max_length=31,
        description=(
            "Environment name from the framework's config (for example dev, qa, staging)."
        ),
    )
    browser: Literal["chromium", "firefox", "webkit"] = "chromium"
    shots: Literal["off", "failure", "success", "all"] = Field(
        "failure", description="When to capture screenshots (UI only)."
    )
    common_cases: bool = Field(False, description="API only: add generated negative cases.")
    workers: int = Field(1, ge=1, le=8, description="Parallel workers.")
    keyword: str | None = Field(None, max_length=120, description="pytest -k expression.")
    node_ids: list[str] = Field(
        default_factory=list,
        max_length=50,
        description=(
            "Exact tests to run, copied from list_tests, e.g. tests/ui/test_login.py::TestLogin::x"
        ),
    )
    ref: str | None = Field(None, max_length=200, description="Git ref. Default: configured.")


class GetRunResultArgs(ToolArgs):
    run_id: str = Field(pattern=r"^[a-f0-9]{32}$", description="The run_id returned by run_tests.")
    nodeid: str | None = Field(
        None,
        max_length=300,
        description=(
            "A test name from 'failures'. When given, returns that test's failure detail."
        ),
    )


class BrowseRepoArgs(ToolArgs):
    path: str = Field(
        "",
        max_length=200,
        description=(
            "File or folder relative to the repo root, e.g. framework/pages or "
            "tests/ui/test_login.py. Empty lists everything readable."
        ),
    )
    start_line: int = Field(1, ge=1, le=100000, description="First line to read (files).")
    ref: str | None = Field(None, max_length=200, description="Git ref. Default: configured.")


class FileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=3, max_length=200, description="Path relative to the repo root.")
    content: str = Field(min_length=1, max_length=30000, description="COMPLETE new file content.")


class DraftChangeArgs(ToolArgs):
    title: str = Field(min_length=5, max_length=80, description="Short summary of the change.")
    files: list[FileInput] = Field(min_length=1, max_length=10)
    node_ids: list[str] = Field(
        default_factory=list,
        max_length=20,
        description=(
            "Tests that prove the change works, e.g. tests/ui/test_x.py::test_y. "
            "Defaults to the new/changed test files."
        ),
    )
    keyword: str | None = Field(None, max_length=120, description="pytest -k expression.")
    env: str | None = Field(None, max_length=31, description="Environment name, e.g. qa.")
    ref: str | None = Field(None, max_length=200, description="Git ref. Default: configured.")


class ApplyChangeArgs(ToolArgs):
    proposal_id: str = Field(pattern=r"^[a-f0-9]{32}$", description="From draft_change.")


# --------------------------------------------------------------------------- handlers
def _search(svc: Services, a: SearchKnowledgeArgs) -> dict[str, Any]:
    chunks = svc.retriever().retrieve(a.query, a.top_k, a.source_type)
    if not chunks:
        return {
            "count": 0,
            "results": [],
            "hint": ("Nothing matched. The topic may not be documented, or the index is empty."),
        }
    return {
        "count": len(chunks),
        "results": [
            {
                "source": c.source,
                "section": c.heading,
                "score": round(c.score, 4),
                "text": c.text[:PASSAGE_CHARS],
            }
            for c in chunks
        ],
    }


def _ask(svc: Services, a: AskKnowledgeArgs) -> dict[str, Any]:
    r = svc.rag().ask(a.question, a.top_k, a.source_type)
    return {
        "run_id": r.run_id,
        "answer": r.answer,
        "abstained": r.abstained,
        "citations": [
            {"index": c.index, "source": c.source, "section": c.heading} for c in r.citations
        ],
        "warnings": r.warnings,
    }


def _list_tests(svc: Services, a: ListTestsArgs) -> dict[str, Any]:
    ids = svc.execution().list_tests(
        RunSpec(target=a.target, suite=a.suite, keyword=a.keyword, ref=a.ref)
    )
    by_file: dict[str, int] = {}
    for node in ids:
        file = node.split("::", 1)[0]
        by_file[file] = by_file.get(file, 0) + 1
    return {
        "total": len(ids),
        "by_file": dict(list(by_file.items())[:MAX_FILES]),
        "tests": ids[:MAX_LISTED_TESTS],
        "truncated": len(ids) > MAX_LISTED_TESTS,
    }


def _summarize(data: dict[str, Any]) -> dict[str, Any]:
    """Small, model-friendly view of a run. Full detail stays on disk."""
    bad = [c for c in data["cases"] if c["status"] in ("failed", "error")]
    return {
        "run_id": data["run_id"],
        "status": data["status"],
        "duration_s": data["duration_s"],
        "commit": data["commit"][:8],
        "total": data["total"],
        "passed": data["passed"],
        "failed": data["failed"],
        "errors": data["errors"],
        "skipped": data["skipped"],
        "failures": [
            {"test": c["nodeid"], "status": c["status"], "message": c["message"][:300]}
            for c in bad[:MAX_FAILURES]
        ],
        "more_failures": max(0, len(bad) - MAX_FAILURES),
        "note": data.get("note"),
    }


def _run_tests(svc: Services, a: RunTestsArgs) -> dict[str, Any]:
    spec = RunSpec(
        target=a.target,
        suite=a.suite,
        env=a.env,
        browser=a.browser,
        shots=a.shots,
        common_cases=a.common_cases,
        workers=a.workers,
        keyword=a.keyword,
        node_ids=tuple(a.node_ids),
        ref=a.ref,
    )
    # Failing TESTS are data (ok=true, status="failed"), not a tool error.
    return _summarize(svc.execution().run_tests(spec).to_dict())


def _get_run_result(svc: Services, a: GetRunResultArgs) -> dict[str, Any]:
    data = svc.execution().get_result(a.run_id)
    if data is None:
        raise ToolFailure(
            "not_found",
            f"No test run with id {a.run_id}.",
            hint="Use the run_id returned by run_tests.",
        )
    if a.nodeid is None:
        return _summarize(data)
    for case in data["cases"]:
        if case["nodeid"] == a.nodeid:
            return {
                "test": case["nodeid"],
                "status": case["status"],
                "duration_s": case["duration_s"],
                "message": case["message"],
                "detail": case["detail"],
            }
    raise ToolFailure(
        "not_found",
        f"Test {a.nodeid} is not part of run {a.run_id}.",
        hint="Copy the test name from 'failures' exactly.",
    )


def _browse(svc: Services, a: BrowseRepoArgs) -> dict[str, Any]:
    return svc.changes().browse(a.path, a.start_line, a.ref)


def _draft(svc: Services, a: DraftChangeArgs) -> dict[str, Any]:
    files = [FileChange(f.path, f.content) for f in a.files]
    return svc.changes().draft(
        a.title, files, node_ids=tuple(a.node_ids), keyword=a.keyword, env=a.env, ref=a.ref
    )


def _apply(svc: Services, a: ApplyChangeArgs) -> dict[str, Any]:
    return svc.changes().apply(a.proposal_id)


def _apply_preview(svc: Services, a: ApplyChangeArgs) -> str:
    return svc.changes().preview(a.proposal_id)


# ------------------------------------------------------------------------ descriptions
SEARCH_DESC = (
    "Search the team's QA knowledge base (requirements, test cases, framework conventions).\n"
    "Returns the most relevant passages with source file and section. Use it before answering "
    "questions about expected behaviour and before writing tests. Works with natural language "
    "and exact IDs such as TC-LOGIN-004 or REQ-CART-001."
)
ASK_DESC = (
    "Answer a question from the knowledge base, with citations.\n"
    "Prefer search_knowledge when you want to read the evidence yourself. Use this when you "
    "need a ready-made cited answer. If the knowledge base does not cover the question, the "
    "result says so (abstained=true)."
)
LIST_TESTS_DESC = (
    "List the automated tests that exist for a target and suite, without running them.\n"
    "Use it to find exact test names before run_tests, or to see what a suite covers. "
    "Reflects committed code only."
)
RUN_TESTS_DESC = (
    "Run automated tests in an isolated checkout of the committed code and return a summary.\n"
    "Takes seconds to minutes. Uncommitted edits are NOT included. Check 'status': "
    "passed | failed (tests failed: a product or test problem) | error (the run itself broke: "
    "read 'note') | no_tests (selection matched nothing) | timeout. Failed tests are listed in "
    "'failures'. Use get_run_result for the detail of one."
)
GET_RESULT_DESC = (
    "Get the stored result of an earlier run_tests call.\n"
    "Without 'nodeid' it returns the summary. With 'nodeid' (copied from 'failures') it returns "
    "that test's failure text, which you need to diagnose the failure."
)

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


def build_registry(services: Services, max_output_chars: int = 8000) -> ToolRegistry:
    reg = ToolRegistry(max_output_chars)
    reg.register(
        ToolSpec(
            name="search_knowledge",
            description=SEARCH_DESC,
            args_model=SearchKnowledgeArgs,
            handler=partial(_search, services),
            risk=Risk.READ,
        )
    )
    reg.register(
        ToolSpec(
            name="ask_knowledge",
            description=ASK_DESC,
            args_model=AskKnowledgeArgs,
            handler=partial(_ask, services),
            risk=Risk.READ,
        )
    )
    reg.register(
        ToolSpec(
            name="list_tests",
            description=LIST_TESTS_DESC,
            args_model=ListTestsArgs,
            handler=partial(_list_tests, services),
            risk=Risk.READ,
        )
    )
    reg.register(
        ToolSpec(
            name="run_tests",
            description=RUN_TESTS_DESC,
            args_model=RunTestsArgs,
            handler=partial(_run_tests, services),
            risk=Risk.EXECUTE,
        )
    )
    reg.register(
        ToolSpec(
            name="get_run_result",
            description=GET_RESULT_DESC,
            args_model=GetRunResultArgs,
            handler=partial(_get_run_result, services),
            risk=Risk.READ,
        )
    )
    reg.register(
        ToolSpec(
            name="browse_repo",
            description=BROWSE_DESC,
            args_model=BrowseRepoArgs,
            handler=partial(_browse, services),
            risk=Risk.READ,
        )
    )
    reg.register(
        ToolSpec(
            name="draft_change",
            description=DRAFT_DESC,
            args_model=DraftChangeArgs,
            handler=partial(_draft, services),
            risk=Risk.EXECUTE,
        )
    )
    reg.register(
        ToolSpec(
            name="apply_change",
            description=APPLY_DESC,
            args_model=ApplyChangeArgs,
            handler=partial(_apply, services),
            risk=Risk.WRITE,
            preview=partial(_apply_preview, services),
        )
    )
    return reg
