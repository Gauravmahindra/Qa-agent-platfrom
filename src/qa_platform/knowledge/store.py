"""Vector store wrapper around Qdrant. The only module that talks to Qdrant."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict
from typing import Any

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient, models

from qa_platform.knowledge.models import ChunkRecord, RetrievedChunk
from qa_platform.observability.tracer import span

EMBED_BATCH = 32


def _filter_for(source: str | None = None, source_type: str | None = None) -> models.Filter | None:
    conditions = []
    if source:
        conditions.append(
            models.FieldCondition(key="source", match=models.MatchValue(value=source))
        )
    if source_type:
        conditions.append(
            models.FieldCondition(key="source_type", match=models.MatchValue(value=source_type))
        )
    return models.Filter(must=conditions) if conditions else None


class KnowledgeStore:
    def __init__(self, client: QdrantClient, embeddings: Embeddings, collection: str) -> None:
        self.client = client
        self.embeddings = embeddings
        self.collection = collection
        self.version = 0  # bumps on every write; lets caches detect changes

    # ---- collection lifecycle -------------------------------------------------
    def exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def ensure_collection(self) -> None:
        if self.exists():
            return
        size = len(self.embeddings.embed_query("dimension probe"))
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
        )

    def reset(self) -> None:
        if self.exists():
            self.client.delete_collection(self.collection)
        self.version += 1
        self.ensure_collection()

    # ---- writes ---------------------------------------------------------------
    def upsert(self, records: list[ChunkRecord]) -> None:
        if not records:
            return
        self.ensure_collection()
        for start in range(0, len(records), EMBED_BATCH):
            batch = records[start : start + EMBED_BATCH]
            with span("embedding", "embed_documents", input={"chunks": len(batch)}) as sp:
                vectors = self.embeddings.embed_documents([r.text for r in batch])
                sp.set_output({"dimensions": len(vectors[0])})
            points = [
                models.PointStruct(
                    id=r.id,
                    vector=vector,
                    payload={k: v for k, v in asdict(r).items() if k != "id"},
                )
                for r, vector in zip(batch, vectors, strict=True)
            ]
            self.client.upsert(collection_name=self.collection, points=points)
        self.version += 1

    def delete_source(self, source: str) -> None:
        if not self.exists():
            return
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(filter=_filter_for(source=source)),
        )
        self.version += 1

    # ---- reads ----------------------------------------------------------------
    def count(self) -> int:
        if not self.exists():
            return 0
        return self.client.count(self.collection, exact=True).count

    def _scroll(self, flt: models.Filter | None = None, page: int = 256) -> Iterator[Any]:
        if not self.exists():
            return
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=flt,
                limit=page,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            yield from points
            if offset is None:
                break

    @staticmethod
    def _to_chunk(point_id: Any, payload: dict[str, Any] | None, score: float) -> RetrievedChunk:
        p = payload or {}
        return RetrievedChunk(
            id=str(point_id),
            text=p.get("text", ""),
            source=p.get("source", ""),
            source_type=p.get("source_type", "general"),
            heading=p.get("heading", ""),
            score=score,
        )

    def source_fingerprint(self, source: str) -> str | None:
        for point in self._scroll(_filter_for(source=source), page=1):
            return (point.payload or {}).get("fingerprint")
        return None

    def sources(self) -> set[str]:
        return {(p.payload or {}).get("source", "") for p in self._scroll()}

    def all_chunks(self) -> list[RetrievedChunk]:
        return [self._to_chunk(p.id, p.payload, 0.0) for p in self._scroll()]

    def dense_search(
        self, query: str, limit: int, source_type: str | None = None
    ) -> list[RetrievedChunk]:
        if not self.exists():
            return []
        with span("embedding", "embed_query", input={"chars": len(query)}):
            vector = self.embeddings.embed_query(query)
        response = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=limit,
            query_filter=_filter_for(source_type=source_type),
            with_payload=True,
        )
        return [self._to_chunk(p.id, p.payload, p.score) for p in response.points]
