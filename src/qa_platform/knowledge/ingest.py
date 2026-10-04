"""Idempotent ingestion: load -> chunk -> (skip unchanged) -> embed -> store."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from qa_platform.knowledge.chunker import CHUNKER_VERSION, chunk_text
from qa_platform.knowledge.loader import load_documents
from qa_platform.knowledge.models import ChunkRecord, SourceDocument
from qa_platform.knowledge.store import KnowledgeStore
from qa_platform.observability.tracer import start_run


@dataclass
class IngestReport:
    indexed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    chunks: int = 0


def _fingerprint(doc: SourceDocument, chunk_size: int, chunk_overlap: int) -> str:
    """Changes when the file OR the chunking settings change."""
    raw = f"{doc.file_hash}|{chunk_size}|{chunk_overlap}|{CHUNKER_VERSION}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _records(
    doc: SourceDocument, fingerprint: str, chunk_size: int, chunk_overlap: int
) -> list[ChunkRecord]:
    records: dict[str, ChunkRecord] = {}
    for chunk in chunk_text(doc.text, chunk_size, chunk_overlap):
        digest = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()[:16]
        chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc.source}:{digest}"))
        records[chunk_id] = ChunkRecord(
            id=chunk_id,
            text=chunk.text,
            source=doc.source,
            source_type=doc.source_type,
            heading=chunk.heading,
            chunk_index=chunk.index,
            fingerprint=fingerprint,
        )
    return list(records.values())


def ingest(
    store: KnowledgeStore,
    root: Path,
    *,
    chunk_size: int,
    chunk_overlap: int,
    rebuild: bool = False,
    prune: bool = True,
) -> IngestReport:
    run_input = {"root": str(root), "rebuild": rebuild}
    with start_run("ingest", input=run_input, tags=["knowledge"]) as run:
        docs = load_documents(root)
        if rebuild:
            store.reset()
        else:
            store.ensure_collection()

        report = IngestReport()
        for doc in docs:
            fingerprint = _fingerprint(doc, chunk_size, chunk_overlap)
            if store.source_fingerprint(doc.source) == fingerprint:
                report.skipped.append(doc.source)
                continue
            records = _records(doc, fingerprint, chunk_size, chunk_overlap)
            # Delete-then-insert is not atomic, but a crash in between is self-healing:
            # the source has no fingerprint, so the next run re-indexes it.
            store.delete_source(doc.source)
            store.upsert(records)
            report.indexed.append(doc.source)
            report.chunks += len(records)

        if prune:
            keep = {d.source for d in docs}
            for stale in sorted(store.sources() - keep):
                store.delete_source(stale)
                report.removed.append(stale)
        run.set_output(asdict(report))
    return report
