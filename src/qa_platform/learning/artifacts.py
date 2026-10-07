"""Turns approved feedback into safe, validated artifacts. Pure functions, no I/O."""

from __future__ import annotations

import re
from typing import Any

from qa_platform.core.errors import LearningError

MAX_TEXT = 1500
MAX_QUESTION = 300
_SECRET_LIKE = re.compile(
    r"(?i)bearer\s+[a-z0-9._\-]{10,}|\bsk-[A-Za-z0-9_\-]{16,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)


def has_secret(text: str) -> bool:
    return _SECRET_LIKE.search(text) is not None


def clean_text(label: str, text: str | None, limit: int = MAX_TEXT) -> str:
    value = (text or "").replace("\r\n", "\n").strip()
    if not value:
        raise LearningError(f"{label} is empty")
    if len(value) > limit:
        raise LearningError(f"{label} is longer than {limit} characters")
    if any(ord(c) < 32 and c not in "\n\t" for c in value):
        raise LearningError(f"{label} contains control characters")
    if any(line.lstrip().startswith("#") for line in value.splitlines()):
        raise LearningError(f"{label} has a line starting with '#', which breaks chunking")
    if has_secret(value):
        raise LearningError(f"{label} looks like it contains a secret")
    return value


def parse_must_include(text: str | None) -> list[list[str]]:
    """'8 percent|8%;tax' -> [['8 percent', '8%'], ['tax']]  (; = AND, | = alternatives)."""
    groups = []
    for group in (text or "").split(";"):
        alternatives = [a.strip() for a in group.split("|") if a.strip()]
        if alternatives:
            groups.append(alternatives)
    return groups


def knowledge_doc(feedback_id: str, question: str, answer: str) -> tuple[str, str]:
    """A markdown file the existing ingest pipeline understands, with a findable ID."""
    fid = feedback_id[:12]
    q = " ".join(clean_text("question", question, MAX_QUESTION).split())
    a = clean_text("correction", answer)
    text = (
        f"# Verified answers\n\n## LEARNED-{fid} {q[:120]}\nQuestion: {q}\nVerified answer: {a}\n"
    )
    return f"learned/fb_{fid}.md", text


def regression_row(
    feedback_id: str,
    question: str,
    *,
    expect: str = "answer",
    source: str | None = None,
    contains: str | None = None,
    reference: str | None = None,
    must_include: list[list[str]] | None = None,
    forbid: tuple[str, ...] = (),
) -> dict[str, Any]:
    """A row in the RagCase format, so the Phase 8 runners can evaluate it unchanged."""
    q = " ".join(clean_text("question", question, MAX_QUESTION).split())
    row: dict[str, Any] = {"id": f"fb_{feedback_id[:12]}", "question": q, "tags": ["feedback"]}
    if expect == "abstain":
        row["answerable"] = False
        if forbid:
            row["must_not_include"] = [clean_text("forbidden text", f, 200) for f in forbid]
        return row
    if expect != "answer":
        raise LearningError("expect must be 'answer' or 'abstain'")
    if not source or not contains:
        raise LearningError(
            "an answerable regression row needs --source and --contains "
            "(or stage --knowledge together with it)"
        )
    row["answerable"] = True
    row["expected_chunks"] = [{"source": source, "contains": contains}]
    if reference:
        row["reference_answer"] = clean_text("reference answer", reference)
    if must_include:
        row["must_include"] = [list(group) for group in must_include]
    return row
