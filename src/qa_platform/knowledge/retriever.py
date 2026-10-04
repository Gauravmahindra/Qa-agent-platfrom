"""Hybrid retrieval: dense + BM25, fused with RRF, optional reranking."""

from __future__ import annotations

import re
from dataclasses import replace
from functools import lru_cache
from typing import Protocol

from rank_bm25 import BM25Okapi

from qa_platform.core.errors import ConfigurationError
from qa_platform.core.settings import get_settings
from qa_platform.knowledge.models import RetrievedChunk
from qa_platform.knowledge.store import KnowledgeStore
from qa_platform.observability.tracer import span

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
RRF_K = 60


def tokenize(text: str) -> list[str]:
    """Keeps identifiers whole AND split: 'tc-login-004' -> tc-login-004, tc, login, 004."""
    tokens: list[str] = []
    for match in _TOKEN.findall(text.lower()):
        tokens.append(match)
        parts = re.split(r"[-_.]", match)
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


def rrf(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """Reciprocal Rank Fusion: an item ranked high by several lists wins."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return scores


class Reranker(Protocol):
    def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            raise ConfigurationError(
                "Install the extra first: pip install -e '.[rerank]'"
            ) from None
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not chunks:
            return []
        scores = self._model.predict([(query, c.text) for c in chunks])
        for chunk, score in zip(chunks, scores, strict=True):
            chunk.rerank_score = float(score)
        return sorted(chunks, key=lambda c: c.rerank_score or 0.0, reverse=True)


@lru_cache(maxsize=1)
def get_reranker() -> Reranker | None:
    s = get_settings()
    provider = s.rerank_provider.lower()
    if provider == "none":
        return None
    if provider == "cross_encoder":
        return CrossEncoderReranker(s.rerank_model)
    raise ConfigurationError(
        f"Unknown rerank provider '{s.rerank_provider}'. Use: none | cross_encoder."
    )


class HybridRetriever:
    def __init__(
        self,
        store: KnowledgeStore,
        reranker: Reranker | None = None,
        candidates: int = 20,
        top_k: int = 5,
    ) -> None:
        self.store = store
        self.reranker = reranker
        self.candidates = candidates
        self.top_k = top_k
        self._cache: tuple[tuple[int, int], BM25Okapi | None, list[RetrievedChunk]] | None = None

    def _bm25(self) -> tuple[BM25Okapi | None, list[RetrievedChunk]]:
        key = (self.store.count(), self.store.version)
        if self._cache is None or self._cache[0] != key:
            chunks = self.store.all_chunks()
            index = BM25Okapi([tokenize(c.text) for c in chunks]) if chunks else None
            self._cache = (key, index, chunks)
        return self._cache[1], self._cache[2]

    def _keyword_search(
        self, query: str, limit: int, source_type: str | None
    ) -> list[RetrievedChunk]:
        index, chunks = self._bm25()
        tokens = tokenize(query)
        if index is None or not tokens:
            return []
        scores = index.get_scores(tokens)
        ranked = sorted(zip(chunks, scores, strict=True), key=lambda p: p[1], reverse=True)
        hits: list[RetrievedChunk] = []
        for chunk, score in ranked:
            if score <= 0:
                break
            if source_type and chunk.source_type != source_type:
                continue
            hits.append(replace(chunk, score=float(score)))
            if len(hits) >= limit:
                break
        return hits

    @staticmethod
    def _fuse(dense: list[RetrievedChunk], keyword: list[RetrievedChunk]) -> list[RetrievedChunk]:
        by_id: dict[str, RetrievedChunk] = {}
        for rank, chunk in enumerate(dense, start=1):
            chunk.dense_rank, chunk.dense_score = rank, chunk.score
            by_id[chunk.id] = chunk
        for rank, chunk in enumerate(keyword, start=1):
            if chunk.id in by_id:
                by_id[chunk.id].keyword_rank = rank
            else:
                chunk.keyword_rank = rank
                by_id[chunk.id] = chunk
        fused = rrf([[c.id for c in dense], [c.id for c in keyword]])
        for chunk_id, chunk in by_id.items():
            chunk.score = fused[chunk_id]
        return sorted(by_id.values(), key=lambda c: c.score, reverse=True)

    def retrieve(
        self, query: str, top_k: int | None = None, source_type: str | None = None
    ) -> list[RetrievedChunk]:
        top_k = top_k or self.top_k
        info = {"query": query, "top_k": top_k, "type": source_type}
        with span("retrieval", "hybrid_search", input=info) as sp:
            dense = self.store.dense_search(query, self.candidates, source_type)
            keyword = self._keyword_search(query, self.candidates, source_type)
            fused = self._fuse(dense, keyword)
            if self.reranker is not None:
                fused = self.reranker.rerank(query, fused[: self.candidates])
            results = fused[:top_k]
            sp.set_output(
                {
                    "results": [
                        {
                            "source": c.source,
                            "heading": c.heading,
                            "score": round(c.score, 4),
                            "dense_rank": c.dense_rank,
                            "keyword_rank": c.keyword_rank,
                        }
                        for c in results
                    ]
                }
            )
        return results
