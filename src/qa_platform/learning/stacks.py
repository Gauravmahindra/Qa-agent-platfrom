"""Builds control/candidate stacks from settings. In-memory indexes: production is untouched."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

from qdrant_client import QdrantClient

from qa_platform.core.settings import get_settings
from qa_platform.gateway.llm import get_chat_model, get_embeddings
from qa_platform.knowledge.ingest import ingest
from qa_platform.knowledge.rag import RagService
from qa_platform.knowledge.retriever import HybridRetriever, get_reranker
from qa_platform.knowledge.store import KnowledgeStore
from qa_platform.learning.check import Stack


def _index(extra_docs: dict[str, str]) -> tuple[HybridRetriever, Callable[[], None]]:
    s = get_settings()
    client = QdrantClient(":memory:")
    store = KnowledgeStore(client, get_embeddings(), "candidate")
    with tempfile.TemporaryDirectory(prefix="qap-candidate-") as tmp:
        kb = Path(tmp) / "kb"
        shutil.copytree(s.knowledge_dir, kb)
        for rel, text in extra_docs.items():
            target = kb / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        ingest(store, kb, chunk_size=s.chunk_size, chunk_overlap=s.chunk_overlap, rebuild=True)
    retriever = HybridRetriever(
        store, reranker=get_reranker(), candidates=s.retrieval_candidates, top_k=s.retrieval_top_k
    )
    return retriever, client.close


def _rag(retriever: HybridRetriever, prompt: str) -> RagService:
    return RagService(retriever, get_chat_model(), get_settings().rag_max_context_chars, prompt)


def build_knowledge_stacks(
    extra_docs: dict[str, str], with_rag: bool
) -> tuple[Stack, Stack, Callable[[], None]]:
    prompt = get_settings().rag_prompt
    control_ret, close_control = _index({})
    try:
        cand_ret, close_cand = _index(extra_docs)
    except Exception:
        close_control()
        raise

    def make(retriever: HybridRetriever) -> Stack:
        return Stack(retriever, _rag(retriever, prompt) if with_rag else None)

    def close() -> None:
        close_control()
        close_cand()

    return make(control_ret), make(cand_ret), close


def build_prompt_stacks(candidate_prompt: str) -> tuple[Stack, Stack, Callable[[], None]]:
    retriever, close = _index({})  # one index: only the prompt differs
    current = get_settings().rag_prompt
    return (
        Stack(retriever, _rag(retriever, current)),
        Stack(retriever, _rag(retriever, candidate_prompt)),
        close,
    )
