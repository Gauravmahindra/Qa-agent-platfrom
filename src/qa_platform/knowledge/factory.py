"""Builds the real (settings-driven) store, retriever and RAG service once per process."""

from __future__ import annotations

import atexit
import contextlib
import re
from functools import lru_cache

from qdrant_client import QdrantClient

from qa_platform.core.settings import get_settings
from qa_platform.gateway.llm import get_chat_model, get_embeddings
from qa_platform.knowledge.rag import RagService
from qa_platform.knowledge.retriever import HybridRetriever, get_reranker
from qa_platform.knowledge.store import KnowledgeStore


def collection_name_for(base: str, embedding_model: str) -> str:
    """The embedding model is part of the name: a new model = a new, empty collection."""
    slug = re.sub(r"[^a-z0-9]+", "_", embedding_model.lower()).strip("_")
    return f"{base}__{slug}"


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    s = get_settings()
    if s.qdrant_url:
        client = QdrantClient(url=s.qdrant_url, timeout=30)
    else:
        s.qdrant_path.mkdir(parents=True, exist_ok=True)
        client = QdrantClient(path=str(s.qdrant_path))
    atexit.register(_close_quietly, client)  # runs while imports still work
    return client


def _close_quietly(client: QdrantClient) -> None:
    with contextlib.suppress(Exception):
        client.close()


@lru_cache(maxsize=1)
def get_store() -> KnowledgeStore:
    s = get_settings()
    name = collection_name_for(s.qdrant_collection, s.embedding_model)
    return KnowledgeStore(get_qdrant_client(), get_embeddings(), name)


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    s = get_settings()
    return HybridRetriever(
        get_store(),
        reranker=get_reranker(),
        candidates=s.retrieval_candidates,
        top_k=s.retrieval_top_k,
    )


@lru_cache(maxsize=1)
def get_rag_service() -> RagService:
    s = get_settings()
    return RagService(get_retriever(), get_chat_model(), s.rag_max_context_chars, s.rag_prompt)


def reset_knowledge_caches() -> None:
    for fn in (get_qdrant_client, get_store, get_retriever, get_rag_service, get_reranker):
        fn.cache_clear()
