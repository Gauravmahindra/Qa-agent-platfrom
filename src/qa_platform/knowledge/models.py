"""Plain data objects shared by the knowledge package."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceDocument:
    source: str  # path relative to the knowledge dir, e.g. requirements/login.md
    source_type: str  # first folder name: requirements | testcases | framework | general
    text: str
    file_hash: str


@dataclass(frozen=True)
class TextChunk:
    text: str
    heading: str  # "Login requirements > REQ-LOGIN-003 Locked out user"
    index: int


@dataclass(frozen=True)
class ChunkRecord:
    """What is stored in the vector DB for one chunk."""

    id: str
    text: str
    source: str
    source_type: str
    heading: str
    chunk_index: int
    fingerprint: str


@dataclass
class RetrievedChunk:
    """A search hit. Rank fields show which retriever found it (great for debugging)."""

    id: str
    text: str
    source: str
    source_type: str
    heading: str
    score: float
    dense_rank: int | None = None
    dense_score: float | None = None
    keyword_rank: int | None = None
    rerank_score: float | None = None
