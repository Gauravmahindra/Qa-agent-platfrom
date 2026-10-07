from pathlib import Path

from qdrant_client import QdrantClient
from tests.conftest import HashEmbeddings

from qa_platform.knowledge.ingest import ingest
from qa_platform.knowledge.retriever import HybridRetriever
from qa_platform.knowledge.store import KnowledgeStore


def make_retriever(docs: dict[str, str], root: Path, name: str) -> HybridRetriever:
    kb = root / name
    for rel, text in docs.items():
        path = kb / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    store = KnowledgeStore(QdrantClient(":memory:"), HashEmbeddings(), name)
    ingest(store, kb, chunk_size=800, chunk_overlap=120)
    return HybridRetriever(store, candidates=10, top_k=5)
