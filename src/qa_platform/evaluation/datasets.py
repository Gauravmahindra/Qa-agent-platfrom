"""Loads and validates JSONL evaluation datasets."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from qa_platform.core.errors import EvaluationError
from qa_platform.evaluation.paths import DATASETS

_ID = re.compile(r"^[A-Za-z0-9_.-]{1,60}$")
STATUSES = ("completed", "awaiting_approval", "limit", "error")
SPEC_KEYS = {"target", "suite", "env", "node_ids", "timeout_s", "keyword"}
EXPECT_KEYS = {
    "status",
    "total",
    "passed",
    "failed",
    "errors",
    "skipped",
    "failed_tests",
    "note_contains",
}


@dataclass(frozen=True)
class Dataset:
    name: str
    version: str  # hash of the file: changes whenever the data changes
    rows: list[dict[str, Any]]


def load_dataset(filename: str, root: Path | None = None) -> Dataset:
    path = (root or DATASETS) / filename
    if not path.is_file():
        raise EvaluationError(f"Dataset not found: {path}")
    raw = path.read_bytes()
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise EvaluationError(f"{filename}:{number}: invalid JSON ({exc})") from None
        if not isinstance(row, dict):
            raise EvaluationError(f"{filename}:{number}: each line must be a JSON object")
        case_id = row.get("id")
        if not isinstance(case_id, str) or not _ID.match(case_id):
            raise EvaluationError(f"{filename}:{number}: 'id' must match {_ID.pattern}")
        if case_id in seen:
            raise EvaluationError(f"{filename}:{number}: duplicate id '{case_id}'")
        seen.add(case_id)
        rows.append(row)
    if not rows:
        raise EvaluationError(f"{filename} has no cases")
    return Dataset(filename, hashlib.sha256(raw).hexdigest()[:12], rows)


# ------------------------------------------------------------------ field helpers
def _fail(row: dict[str, Any], message: str) -> NoReturn:
    raise EvaluationError(f"{row.get('id')}: {message}")


def _str(row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        _fail(row, f"'{key}' must be a non-empty string")
    return value


def _opt_str(row: dict[str, Any], key: str) -> str | None:
    return None if row.get(key) is None else _str(row, key)


def _strs(row: dict[str, Any], key: str) -> tuple[str, ...]:
    value = row.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        _fail(row, f"'{key}' must be a list of strings")
    return tuple(value)


def _groups(row: dict[str, Any], key: str) -> tuple[tuple[str, ...], ...]:
    """A list whose items are a string, or a list of alternatives (any one is enough)."""
    value = row.get(key, [])
    if not isinstance(value, list):
        _fail(row, f"'{key}' must be a list")
    groups: list[tuple[str, ...]] = []
    for item in value:
        if isinstance(item, str):
            groups.append((item,))
        elif isinstance(item, list) and item and all(isinstance(x, str) for x in item):
            groups.append(tuple(item))
        else:
            _fail(row, f"'{key}' items must be a string or a list of strings")
    return tuple(groups)


# ------------------------------------------------------------------------- cases
@dataclass(frozen=True)
class RagCase:
    id: str
    question: str
    answerable: bool
    expected_chunks: tuple[dict[str, str], ...] = ()
    reference_answer: str | None = None
    must_include: tuple[tuple[str, ...], ...] = ()
    must_not_include: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()


def parse_rag(row: dict[str, Any]) -> RagCase:
    answerable = row.get("answerable")
    if not isinstance(answerable, bool):
        _fail(row, "'answerable' must be true or false")
    chunks = row.get("expected_chunks", [])
    valid = isinstance(chunks, list) and all(
        isinstance(c, dict) and isinstance(c.get("source"), str) for c in chunks
    )
    if not valid:
        _fail(row, "'expected_chunks' must be a list of objects with a 'source'")
    if answerable and not chunks:
        _fail(row, "answerable questions need expected_chunks")
    if not answerable and chunks:
        _fail(row, "unanswerable questions must not list expected_chunks")
    return RagCase(
        id=row["id"],
        question=_str(row, "question"),
        answerable=answerable,
        expected_chunks=tuple(chunks),
        reference_answer=_opt_str(row, "reference_answer"),
        must_include=_groups(row, "must_include"),
        must_not_include=_strs(row, "must_not_include"),
        tags=_strs(row, "tags"),
    )


@dataclass(frozen=True)
class AgentCase:
    id: str
    task: str
    skill: str | None = None
    scenario: str = "smoke_pass"
    expected_tools: tuple[str, ...] = ()
    expected_one_of: tuple[tuple[str, ...], ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    expected_order: tuple[str, ...] = ()
    expected_args: dict[str, dict[str, Any]] | None = None
    max_tool_calls: int = 6
    expected_status: str = "completed"
    answer_any: tuple[tuple[str, ...], ...] = ()
    answer_forbidden: tuple[str, ...] = ()


def parse_agent(row: dict[str, Any]) -> AgentCase:
    args = row.get("expected_args", {})
    if not isinstance(args, dict) or not all(isinstance(v, dict) for v in args.values()):
        _fail(row, "'expected_args' must map a tool name to an object")
    status = row.get("expected_status", "completed")
    if status not in STATUSES:
        _fail(row, f"'expected_status' must be one of {STATUSES}")
    limit = row.get("max_tool_calls", 6)
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        _fail(row, "'max_tool_calls' must be a positive integer")
    return AgentCase(
        id=row["id"],
        task=_str(row, "task"),
        skill=_opt_str(row, "skill"),
        scenario=row.get("scenario", "smoke_pass"),
        expected_tools=_strs(row, "expected_tools"),
        expected_one_of=_groups(row, "expected_one_of"),
        forbidden_tools=_strs(row, "forbidden_tools"),
        expected_order=_strs(row, "expected_order"),
        expected_args=args,
        max_tool_calls=limit,
        expected_status=status,
        answer_any=_groups(row, "answer_any"),
        answer_forbidden=_strs(row, "answer_forbidden"),
    )


@dataclass(frozen=True)
class ExecutionCase:
    id: str
    spec: dict[str, Any]
    expected: dict[str, Any]


def parse_execution(row: dict[str, Any]) -> ExecutionCase:
    spec, expected = row.get("spec"), row.get("expected")
    if not isinstance(spec, dict) or not set(spec) <= SPEC_KEYS:
        _fail(row, f"'spec' must be an object using only {sorted(SPEC_KEYS)}")
    if not isinstance(expected, dict) or "status" not in expected:
        _fail(row, "'expected' must be an object with at least 'status'")
    if not set(expected) <= EXPECT_KEYS:
        _fail(row, f"'expected' may only use {sorted(EXPECT_KEYS)}")
    return ExecutionCase(row["id"], spec, expected)


@dataclass(frozen=True)
class GenerationCase:
    id: str
    task: str
    skill: str
    expects_text: tuple[str, ...] = ()
    allowed_prefixes: tuple[str, ...] = ()


def parse_generation(row: dict[str, Any]) -> GenerationCase:
    return GenerationCase(
        row["id"],
        _str(row, "task"),
        _str(row, "skill"),
        _strs(row, "expects_text"),
        _strs(row, "allowed_prefixes"),
    )


@dataclass(frozen=True)
class CalibrationCase:
    id: str
    metric: str  # faithfulness | correctness
    question: str
    context: tuple[str, ...]
    answer: str
    reference: str | None
    expected_pass: bool


def parse_calibration(row: dict[str, Any]) -> CalibrationCase:
    metric = row.get("metric")
    if metric not in ("faithfulness", "correctness"):
        _fail(row, "'metric' must be faithfulness or correctness")
    if not isinstance(row.get("expected_pass"), bool):
        _fail(row, "'expected_pass' must be true or false")
    case = CalibrationCase(
        row["id"],
        metric,
        row.get("question", ""),
        _strs(row, "context"),
        _str(row, "answer"),
        _opt_str(row, "reference"),
        row["expected_pass"],
    )
    if metric == "faithfulness" and not case.context:
        _fail(row, "faithfulness cases need 'context'")
    if metric == "correctness" and not case.reference:
        _fail(row, "correctness cases need 'reference'")
    return case


def _load(filename: str, parse, root: Path | None):  # type: ignore[no-untyped-def]
    dataset = load_dataset(filename, root)
    return dataset, [parse(row) for row in dataset.rows]


def load_rag_cases(root: Path | None = None) -> tuple[Dataset, list[RagCase]]:
    return _load("rag_questions.jsonl", parse_rag, root)


def load_agent_cases(root: Path | None = None) -> tuple[Dataset, list[AgentCase]]:
    return _load("agent_tasks.jsonl", parse_agent, root)


def load_execution_cases(root: Path | None = None) -> tuple[Dataset, list[ExecutionCase]]:
    return _load("execution_cases.jsonl", parse_execution, root)


def load_generation_cases(root: Path | None = None) -> tuple[Dataset, list[GenerationCase]]:
    return _load("generation_tasks.jsonl", parse_generation, root)


def load_calibration_cases(root: Path | None = None) -> tuple[Dataset, list[CalibrationCase]]:
    return _load("judge_calibration.jsonl", parse_calibration, root)


FEEDBACK_FILE = "feedback_regressions.jsonl"


def feedback_file_has_cases(root: Path | None = None) -> bool:
    path = (root or DATASETS) / FEEDBACK_FILE
    if not path.is_file():
        return False
    return any(line.strip() for line in path.read_text(encoding="utf-8").splitlines())


def load_feedback_cases(root: Path | None = None) -> tuple[Dataset, list[RagCase]]:
    """No lessons yet is a normal state, not an error."""
    if not feedback_file_has_cases(root):
        return Dataset(FEEDBACK_FILE, "empty", []), []
    return _load(FEEDBACK_FILE, parse_rag, root)
