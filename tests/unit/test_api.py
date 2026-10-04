import pytest
from fastapi.testclient import TestClient

from qa_platform.api.app import app, rag_service, retriever_dep
from qa_platform.core.settings import get_settings
from qa_platform.knowledge.models import RetrievedChunk
from qa_platform.knowledge.rag import Citation, RagAnswer
from qa_platform.observability.tracer import start_run

pytestmark = pytest.mark.unit


class FakeRag:
    def ask(self, question, top_k=None, source_type=None):
        cite = Citation(1, "a.md", "Codes", "404 means not found")
        return RagAnswer("run1", question, "Use 404 [1].", [cite])


class FakeRetriever:
    def retrieve(self, query, top_k=None, source_type=None):
        chunk = RetrievedChunk("1", "text", "a.md", "requirements", "H", 0.5, dense_rank=1)
        return [chunk]


@pytest.fixture
def client(db):
    app.dependency_overrides[rag_service] = lambda: FakeRag()
    app.dependency_overrides[retriever_dep] = lambda: FakeRetriever()
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_query_returns_answer_and_citations(client):
    resp = client.post("/v1/query", json={"question": "Which code means not found?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Use 404 [1]."
    assert body["citations"][0]["source"] == "a.md"


def test_short_question_is_rejected(client):
    assert client.post("/v1/query", json={"question": "hi"}).status_code == 422


def test_search_returns_scored_chunks(client):
    resp = client.post("/v1/search", json={"question": "anything"})
    assert resp.json()[0]["dense_rank"] == 1


def test_api_key_is_enforced_when_configured(client, monkeypatch):
    monkeypatch.setenv("QAP_API_KEY", "s3cret")
    get_settings.cache_clear()
    payload = {"question": "Which code means not found?"}

    assert client.post("/v1/query", json=payload).status_code == 401
    assert client.post("/v1/query", json=payload, headers={"x-api-key": "bad"}).status_code == 401
    assert (
        client.post("/v1/query", json=payload, headers={"x-api-key": "s3cret"}).status_code == 200
    )
    assert client.get("/health").status_code == 200  # health stays open

    monkeypatch.delenv("QAP_API_KEY")
    get_settings.cache_clear()


def test_feedback_is_stored_as_pending(client):
    with start_run("rag_query") as run:
        pass
    ok = client.post("/v1/feedback", json={"run_id": run.id, "rating": "reject"})
    assert ok.json()["review_status"] == "pending"
    missing = client.post("/v1/feedback", json={"run_id": "nope", "rating": "accept"})
    assert missing.status_code == 404
