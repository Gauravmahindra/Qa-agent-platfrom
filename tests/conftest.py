import math
import re
import zlib

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from qdrant_client import QdrantClient

from qa_platform.core.settings import get_settings
from qa_platform.knowledge.store import KnowledgeStore
from qa_platform.storage.db import init_db, reset_db_caches


@pytest.fixture
def db(tmp_path, monkeypatch):
    """A fresh empty SQLite database per test."""
    monkeypatch.setenv("QAP_DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("QAP_TRACING_ENABLED", "true")
    get_settings.cache_clear()
    reset_db_caches()
    init_db()
    yield
    reset_db_caches()
    get_settings.cache_clear()


class HashEmbeddings(Embeddings):
    """Deterministic bag-of-words embeddings: similar words give similar vectors."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            vec[zlib.crc32(word.encode()) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class StubLLM:
    """Returns a fixed reply and records what it was asked."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list = []

    def invoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content=self.reply)


@pytest.fixture
def stub_llm():
    return StubLLM


@pytest.fixture
def store():
    client = QdrantClient(":memory:")
    s = KnowledgeStore(client, HashEmbeddings(), "test_collection")
    s.ensure_collection()
    yield s
    client.close()


@pytest.fixture
def kb_dir(tmp_path):
    root = tmp_path / "kb"
    (root / "requirements").mkdir(parents=True)
    (root / "testcases").mkdir()
    (root / "requirements" / "login.md").write_text(
        "# Login\n\n## Valid credentials\nA standard user lands on the inventory page.\n\n"
        "## Locked users\nA locked out user sees: Sorry, this user has been locked out.\n\n"
        "## Missing fields\nAn empty username shows Username is required.\n"
    )
    (root / "requirements" / "checkout.md").write_text(
        "# Checkout\n\n## Shipping information\nFirst name, last name and postal code "
        "are mandatory.\n\n## Order summary\nItem total, tax and total price are shown.\n"
    )
    (root / "testcases" / "cases.md").write_text(
        "# Test cases\n\n## TC-LOGIN-004\nVerify that a blocked account cannot sign in.\n\n"
        "## TC-CART-001\nAdd the backpack to the cart and verify the badge shows 1.\n"
    )
    return root
