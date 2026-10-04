"""Structure-aware chunking: split by headings, then by size with overlap."""

from __future__ import annotations

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from qa_platform.core.errors import ConfigurationError
from qa_platform.knowledge.models import TextChunk

CHUNKER_VERSION = 1  # bump when chunking logic changes: forces re-indexing
HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def _heading_path(metadata: dict[str, str]) -> str:
    return " > ".join(metadata[key] for _, key in HEADERS if key in metadata)


def _header_only(text: str) -> bool:
    return all(not line.strip() or line.strip().startswith("#") for line in text.splitlines())


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[TextChunk]:
    if chunk_overlap >= chunk_size:
        raise ConfigurationError("chunk_overlap must be smaller than chunk_size")
    sections = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS, strip_headers=False
    ).split_text(text)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    chunks: list[TextChunk] = []
    for section in sections:
        heading = _heading_path(section.metadata)
        for piece in splitter.split_text(section.page_content):
            piece = piece.strip()
            if not piece or _header_only(piece):
                continue
            # Contextual header: later pieces of a long section keep their heading path,
            # so "Expected: the error is shown" is never an orphan.
            if heading and not piece.startswith("#"):
                piece = f"[{heading}]\n{piece}"
            chunks.append(TextChunk(text=piece, heading=heading, index=len(chunks)))
    return chunks
