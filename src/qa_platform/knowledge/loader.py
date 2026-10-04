"""Reads documents from the knowledge directory."""

from __future__ import annotations

import hashlib
from pathlib import Path

from qa_platform.core.errors import ConfigurationError
from qa_platform.knowledge.models import SourceDocument

SUPPORTED_SUFFIXES = {".md", ".txt"}


def load_documents(root: Path) -> list[SourceDocument]:
    if not root.is_dir():
        raise ConfigurationError(f"Knowledge directory not found: {root.resolve()}")
    docs: list[SourceDocument] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        rel = path.relative_to(root)
        docs.append(
            SourceDocument(
                source=rel.as_posix(),
                source_type=rel.parts[0] if len(rel.parts) > 1 else "general",
                text=text,
                file_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            )
        )
    if not docs:
        # Safety net: pruning against an empty folder would delete the whole index.
        raise ConfigurationError(f"No .md/.txt documents found under {root.resolve()}")
    return docs
