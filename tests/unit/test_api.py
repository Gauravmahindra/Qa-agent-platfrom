import pytest
from fastapi.testclient import TestClient

from qa_platform.agent.service import AgentResult
from qa_platform.api.app import agent_dep, app, rag_service, retriever_dep
from qa_platform.core.errors import AgentError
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


class FakeAgent:
    def run(self, task, thread_id=None, skill=None):
        return AgentResult(
            "r1",
            thread_id or "t1",
            "awaiting_approval",
            "wait",
            1,
            None,
            [],
            {"calls": [{"tool": "deploy", "args": {}}]},
        )

    def resume(self, thread_id, approve, reason=None):
        if thread_id == "nothing":
            raise AgentError("nothing waiting")
        return AgentResult("r2", thread_id, "completed", "done", 2, None, [])


def test_agent_run_and_decision_endpoints(client):
    app.dependency_overrides[agent_dep] = lambda: FakeAgent()
    paused = client.post("/v1/agent/run", json={"task": "deploy to qa"}).json()
    assert paused["status"] == "awaiting_approval"
    done = client.post(f"/v1/agent/{paused['thread_id']}/decision", json={"approve": True})
    assert done.json()["status"] == "completed"
    assert client.post("/v1/agent/nothing/decision", json={"approve": True}).status_code == 400
    assert client.post("/v1/agent/bad id!/decision", json={"approve": True}).status_code == 422


def test_a_correction_needs_text(client):
    with start_run("rag_query") as run:
        pass
    bare = client.post("/v1/feedback", json={"run_id": run.id, "rating": "correct"})
    assert bare.status_code == 422
    full = client.post(
        "/v1/feedback",
        json={"run_id": run.id, "rating": "correct", "correction": "Tax is 8 percent."},
    )
    assert full.json()["review_status"] == "pending"


def test_production_refuses_to_start_without_an_api_key(db, monkeypatch):
    from qa_platform.core.errors import ConfigurationError

    monkeypatch.setenv("QAP_ENV", "prod")
    monkeypatch.delenv("QAP_API_KEY", raising=False)
    get_settings.cache_clear()
    try:
        with pytest.raises(ConfigurationError, match="QAP_API_KEY"), TestClient(app):
            pass
    finally:
        monkeypatch.delenv("QAP_ENV")
        get_settings.cache_clear()
