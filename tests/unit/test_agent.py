from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from tests.unit.agent_fakes import BrokenChat, ScriptedChat, make_agent_registry, tool_msg

from qa_platform.agent.graph import AgentLimits, build_agent_graph
from qa_platform.agent.service import AgentService
from qa_platform.core.errors import AgentError
from qa_platform.storage import repository as repo

pytestmark = pytest.mark.unit


def make_service(script=None, *, model=None, limits=None, allowed=None, skills=None):
    registry, calls = make_agent_registry()
    model = model or ScriptedChat(script=script)
    limits = limits or AgentLimits()
    graph = build_agent_graph(
        model,
        registry,
        allowed=allowed,
        limits=limits,
        checkpointer=MemorySaver(),
        system_prompt="You are a test agent.",
        skills=skills,
    )
    return AgentService(graph, limits, skills=tuple(skills or ())), model, calls


def test_answers_directly_without_tools(db):
    service, _, calls = make_service([AIMessage(content="Hello.")])
    result = service.run("say hello")
    assert (result.status, result.answer, result.tool_calls) == ("completed", "Hello.", [])
    assert calls["echo"] == 0


def test_tool_call_then_answer(db):
    service, model, calls = make_service(
        [tool_msg(("echo", {"text": "hi"})), AIMessage(content="It said hi.")]
    )
    result = service.run("echo hi")
    assert result.status == "completed" and result.steps == 2
    assert result.tool_calls == [
        {"tool": "echo", "args": {"text": "hi"}, "ok": True, "error_code": None}
    ]
    assert calls["echo"] == 1
    assert "hi" in str(model.seen[-1][-1].content)  # the model saw the tool result


def test_bad_arguments_come_back_as_a_correctable_error(db):
    service, _, calls = make_service(
        [
            tool_msg(("echo", {"txt": "oops"})),
            tool_msg(("echo", {"text": "fixed"})),
            AIMessage(content="Done."),
        ]
    )
    result = service.run("go")
    assert [(t["ok"], t["error_code"]) for t in result.tool_calls] == [
        (False, "invalid_arguments"),
        (True, None),
    ]
    assert calls["echo"] == 1 and result.status == "completed"


def test_identical_repeated_calls_are_blocked(db):
    script = [tool_msg(("echo", {"text": "x"})) for _ in range(6)]
    service, _, calls = make_service(
        [*script, AIMessage(content="giving up")], limits=AgentLimits(max_steps=10)
    )
    result = service.run("loop")
    assert calls["echo"] == 2  # max_repeat
    assert "repeated_call" in [t["error_code"] for t in result.tool_calls]
    assert result.status == "completed"


def test_step_limit_stops_a_runaway_agent(db):
    script = [tool_msg(("echo", {"text": f"v{i}"})) for i in range(20)]
    service, _, _ = make_service(script, limits=AgentLimits(max_steps=3))
    result = service.run("loop forever")
    assert (result.status, result.stop_reason) == ("limit", "max_steps")
    assert "step limit" in result.answer


def test_tool_call_budget_answers_every_pending_call(db):
    three = tool_msg(*[("echo", {"text": f"v{i}"}) for i in range(3)])
    service, _, calls = make_service([three], limits=AgentLimits(max_tool_calls=2))
    result = service.run("too many")
    assert (result.status, result.stop_reason) == ("limit", "max_tool_calls")
    assert calls["echo"] == 0
    assert [t["error_code"] for t in result.tool_calls] == ["budget_exhausted"] * 3


def test_write_tool_pauses_for_approval_then_runs(db):
    service, _, calls = make_service(
        [tool_msg(("deploy", {"target": "qa"})), AIMessage(content="Deployed.")]
    )
    paused = service.run("deploy to qa")
    assert paused.status == "awaiting_approval"
    assert paused.pending_approval["calls"][0]["tool"] == "deploy"
    assert calls["deploy"] == 0  # nothing ran yet

    done = service.resume(paused.thread_id, approve=True)
    assert (done.status, done.answer) == ("completed", "Deployed.")
    assert calls["deploy"] == 1


def test_rejection_is_explained_to_the_model_and_nothing_runs(db):
    service, model, calls = make_service(
        [tool_msg(("deploy", {"target": "qa"})), AIMessage(content="Okay, not deploying.")]
    )
    paused = service.run("deploy to qa")
    done = service.resume(paused.thread_id, approve=False, reason="not now")
    assert calls["deploy"] == 0 and done.status == "completed"
    assert any("rejected_by_human" in str(m.content) for m in model.seen[-1])


def test_resume_needs_a_pending_approval(db):
    service, _, _ = make_service([AIMessage(content="ok")])
    finished = service.run("hi")
    with pytest.raises(AgentError, match="nothing waiting"):
        service.resume(finished.thread_id, approve=True)


def test_cannot_start_a_task_while_an_approval_is_pending(db):
    service, _, _ = make_service([tool_msg(("deploy", {"target": "qa"}))])
    paused = service.run("deploy")
    with pytest.raises(AgentError, match="waiting for an approval"):
        service.run("another task", thread_id=paused.thread_id)


def test_model_outage_ends_cleanly(db):
    service, _, _ = make_service(model=BrokenChat())
    result = service.run("anything")
    assert (result.status, result.stop_reason) == ("error", "model_error")
    assert "language model" in result.answer


def test_hidden_tools_cannot_be_called_even_if_the_model_tries(db):
    service, _, calls = make_service(
        [tool_msg(("deploy", {"target": "qa"})), AIMessage(content="could not")], allowed={"echo"}
    )
    result = service.run("deploy")
    assert result.tool_calls[0]["error_code"] == "unknown_tool"
    assert calls["deploy"] == 0


def test_thread_memory_and_per_task_budgets(db):
    service, model, _ = make_service(
        [tool_msg(("echo", {"text": "a"})), AIMessage(content="first"), AIMessage(content="second")]
    )
    first = service.run("first task")
    second = service.run("second task", thread_id=first.thread_id)
    assert second.tool_calls == []  # trace shows this turn only
    assert second.steps == 1  # budget reset
    assert "first task" in str([m.content for m in model.seen[-1]])


def test_run_is_traced_with_tool_spans_inside_it(db):
    service, _, _ = make_service([tool_msg(("echo", {"text": "hi"})), AIMessage(content="done")])
    result = service.run("trace me")
    record = repo.find_run(result.run_id)
    assert record.kind == "agent_task" and record.output["tools"] == ["echo"]
    spans = repo.get_spans(result.run_id)
    assert [s.name for s in spans if s.kind == "tool"] == ["echo"]
    assert repo.list_runs(kind="tool_call") == []


def test_hidden_write_tool_never_asks_a_human(db):
    service, _, calls = make_service(
        [tool_msg(("deploy", {"target": "qa"})), AIMessage(content="could not")],
        allowed={"echo"},
    )
    result = service.run("deploy")
    assert result.status == "completed"
    assert result.pending_approval is None
    assert calls["deploy"] == 0


def test_approval_request_shows_a_preview_of_the_action(db):
    service, _, _ = make_service([tool_msg(("deploy", {"target": "qa"}))])
    paused = service.run("deploy")
    assert paused.pending_approval["calls"][0]["preview"] == "Would deploy qa"


def test_skill_playbook_is_added_to_the_system_prompt(db):
    service, model, _ = make_service(
        [AIMessage(content="ok")], skills={"generate_tests": "PLAYBOOK-XYZ"}
    )
    service.run("write tests", skill="generate_tests")
    service.run("plain question")
    assert "PLAYBOOK-XYZ" in model.seen[0][0].content
    assert "PLAYBOOK-XYZ" not in model.seen[1][0].content


def test_unknown_skill_is_rejected(db):
    service, _, _ = make_service([AIMessage(content="ok")], skills={"a": "x"})
    with pytest.raises(AgentError, match="Unknown skill"):
        service.run("hi", skill="nope")


def test_missing_preview_is_flagged_not_hidden(db):
    registry, _ = make_agent_registry()
    registry._tools["deploy"] = replace(registry.get("deploy"), preview=lambda a: 1 / 0)
    limits = AgentLimits()
    graph = build_agent_graph(
        ScriptedChat(script=[tool_msg(("deploy", {"target": "qa"}))]),
        registry,
        limits=limits,
        checkpointer=MemorySaver(),
        system_prompt="x",
    )
    paused = AgentService(graph, limits).run("deploy")
    assert "PREVIEW UNAVAILABLE" in paused.pending_approval["calls"][0]["preview"]
