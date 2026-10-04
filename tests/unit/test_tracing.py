from uuid import uuid4

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from qa_platform.observability.langchain_handler import TraceHandler
from qa_platform.observability.tracer import span, start_run
from qa_platform.storage import repository as repo

pytestmark = pytest.mark.unit


def test_successful_run_is_recorded(db):
    with start_run("demo", input={"q": "hi"}, tags=["t"]) as run:
        run.set_output({"answer": "ok"})
    rec = repo.find_run(run.id)
    assert rec.status == "succeeded"
    assert rec.output == {"answer": "ok"}
    assert rec.duration_ms is not None
    assert "llm" in rec.config


def test_failed_run_records_error_and_reraises(db):
    with pytest.raises(ValueError, match="boom"), start_run("demo") as run:
        raise ValueError("boom")
    rec = repo.find_run(run.id)
    assert rec.status == "failed"
    assert "ValueError: boom" in rec.error


def test_nested_spans_link_to_their_parent(db):
    with start_run("demo") as run, span("node", "outer"), span("tool", "inner"):
        pass
    by_name = {s.name: s for s in repo.get_spans(run.id)}
    assert by_name["outer"].parent_id is None
    assert by_name["inner"].parent_id == by_name["outer"].id


def test_failed_span_is_marked_failed(db):
    with pytest.raises(RuntimeError), start_run("demo") as run, span("tool", "flaky"):
        raise RuntimeError("tool crashed")
    spans = repo.get_spans(run.id)
    assert spans[0].status == "failed"
    assert "tool crashed" in spans[0].error


def test_span_outside_a_run_is_a_noop(db):
    with span("tool", "orphan") as sp:
        sp.set_output(1)
    assert repo.list_runs() == []


def test_storage_failure_never_breaks_the_app(db, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("db down")

    monkeypatch.setattr(repo, "create_run", boom)
    with start_run("demo"):
        result = 42
    assert result == 42


def test_secrets_are_redacted_before_storage(db):
    with (
        start_run("demo", input={"password": "hunter2"}) as run,
        span("tool", "t", input={"api_key": "abc"}),
    ):
        pass
    assert repo.find_run(run.id).input == {"password": "***"}
    assert repo.get_spans(run.id)[0].input == {"api_key": "***"}


def test_model_calls_are_traced_automatically(db):
    llm = FakeListChatModel(responses=["pong"], callbacks=[TraceHandler()])
    with start_run("demo") as run:
        assert llm.invoke("ping").content == "pong"
    spans = repo.get_spans(run.id)
    assert [s.kind for s in spans] == ["llm"]
    assert spans[0].status == "succeeded"
    assert spans[0].output["text"] == "pong"


def test_handler_records_tokens_model_and_tool_calls(db):
    handler = TraceHandler()
    rid = uuid4()
    message = AIMessage(
        content="",
        tool_calls=[{"name": "run_tests", "args": {"suite": "smoke"}, "id": "1"}],
        usage_metadata={"input_tokens": 3, "output_tokens": 5, "total_tokens": 8},
    )
    with start_run("demo") as run:
        handler.on_chat_model_start(
            {"name": "X"},
            [[HumanMessage(content="run smoke")]],
            run_id=rid,
            metadata={"ls_model_name": "m1"},
        )
        handler.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]), run_id=rid)
    span_rec = repo.get_spans(run.id)[0]
    assert (span_rec.model, span_rec.tokens_in, span_rec.tokens_out) == ("m1", 3, 5)
    assert span_rec.output["tool_calls"] == [{"name": "run_tests", "args": {"suite": "smoke"}}]


def test_handler_marks_llm_errors(db):
    handler = TraceHandler()
    rid = uuid4()
    with start_run("demo") as run:
        handler.on_chat_model_start({"name": "X"}, [[HumanMessage(content="hi")]], run_id=rid)
        handler.on_llm_error(TimeoutError("slow"), run_id=rid)
    assert repo.get_spans(run.id)[0].status == "failed"


def test_feedback_needs_approval_before_use(db):
    with start_run("demo") as run:
        pass
    fid = repo.add_feedback(run.id, "correct", comment="wrong code", correction="use 404")
    assert [f.id for f in repo.list_feedback("pending")] == [fid]
    repo.review_feedback(fid, approve=True)
    assert [f.id for f in repo.list_feedback("approved")] == [fid]
    with pytest.raises(ValueError):
        repo.add_feedback(run.id, "maybe")


def test_eval_results_roundtrip_and_summary(db):
    eid = repo.create_eval_run("rag", "golden_v1", "1", "abc123", {"k": 4})
    repo.add_eval_results(
        eid,
        [
            {
                "case_id": "c1",
                "metric": "faithfulness",
                "score": 0.9,
                "threshold": 0.7,
                "passed": True,
            },
            {
                "case_id": "c2",
                "metric": "faithfulness",
                "score": 0.5,
                "threshold": 0.7,
                "passed": False,
            },
        ],
    )
    repo.finish_eval_run(eid, "completed")
    summary = repo.eval_summary(eid)["faithfulness"]
    assert summary["avg_score"] == pytest.approx(0.7)
    assert summary["pass_rate"] == 0.5
