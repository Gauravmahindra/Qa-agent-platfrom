import pytest
from pydantic import Field

from qa_platform.core.errors import ChangeRejectedError, ConfigurationError, ExecutionError
from qa_platform.observability.tracer import start_run
from qa_platform.storage import repository as repo
from qa_platform.tools.base import Risk, ToolArgs, ToolFailure, ToolResult, ToolSpec
from qa_platform.tools.registry import ToolRegistry

pytestmark = pytest.mark.unit


class EchoArgs(ToolArgs):
    text: str = Field(min_length=1)
    times: int = Field(1, ge=1, le=3)


def make_registry(handler=None, risk=Risk.READ, max_chars=8000):
    reg = ToolRegistry(max_output_chars=max_chars)
    reg.register(
        ToolSpec(
            name="echo",
            description="Echo text back.",
            args_model=EchoArgs,
            handler=handler or (lambda a: {"echo": a.text * a.times}),
            risk=risk,
        )
    )
    return reg


def test_successful_call(db):
    result = make_registry().call("echo", {"text": "hi", "times": 2})
    assert result.ok and result.data == {"echo": "hihi"}


def test_unknown_and_disallowed_tools_look_the_same(db):
    reg = make_registry()
    unknown = reg.call("nope", {})
    hidden = reg.call("echo", {"text": "x"}, allowed=set())
    assert unknown.error.code == hidden.error.code == "unknown_tool"
    assert "Available: []" in hidden.error.message


def test_invalid_arguments_are_explained_and_retryable(db):
    result = make_registry().call("echo", {"times": 9})
    assert result.error.code == "invalid_arguments" and result.error.retryable
    assert "text" in result.error.message and "times" in result.error.message


def test_invented_arguments_are_rejected(db):
    result = make_registry().call("echo", {"text": "a", "shell": "rm -rf /"})
    assert not result.ok and "shell" in result.error.message


def test_blank_values_count_as_missing(db):
    result = make_registry().call("echo", {"text": "a", "times": ""})
    assert result.ok and result.data == {"echo": "a"}


def test_tool_failure_is_passed_through_with_hint(db):
    def handler(_args):
        raise ToolFailure("not_found", "no such thing", hint="try x")

    error = make_registry(handler).call("echo", {"text": "a"}).error
    assert (error.code, error.hint, error.retryable) == ("not_found", "try x", False)


@pytest.mark.parametrize(
    ("exc", "code", "retryable"),
    [
        (ConfigurationError("bad"), "not_configured", False),
        (ExecutionError("nope"), "execution_error", False),
        (ConnectionError("down"), "dependency_unavailable", True),
        (TimeoutError("slow"), "dependency_unavailable", True),
    ],
)
def test_known_errors_are_mapped(db, exc, code, retryable):
    def handler(_args):
        raise exc

    error = make_registry(handler).call("echo", {"text": "a"}).error
    assert (error.code, error.retryable) == (code, retryable)


def test_unexpected_errors_do_not_leak_details(db):
    def handler(_args):
        raise RuntimeError("password=hunter2 at /Users/me/secret")

    error = make_registry(handler).call("echo", {"text": "a"}).error
    assert error.code == "internal_error"
    assert "hunter2" not in error.message and "RuntimeError" in error.message


def test_output_is_redacted_on_the_way_out(db):
    reg = make_registry(lambda a: {"token": "abc123", "ok": 1})
    assert reg.call("echo", {"text": "a"}).data == {"token": "***", "ok": 1}


def test_oversized_output_becomes_valid_truncated_json():
    import json

    result = ToolResult.success({"blob": "x" * 1900})
    data = json.loads(result.to_json(max_chars=300))
    assert data["truncated"] is True and "preview" in data


def test_write_tools_need_approval(db):
    assert make_registry(risk=Risk.WRITE).get("echo").needs_approval
    assert not make_registry(risk=Risk.READ).get("echo").needs_approval


def test_duplicate_registration_fails(db):
    reg = make_registry()
    with pytest.raises(ValueError, match="already registered"):
        reg.register(reg.get("echo"))


def test_standalone_call_is_traced_as_a_run(db):
    make_registry().call("echo", {"text": "hi"})
    assert repo.list_runs(kind="tool_call")[0].status == "succeeded"


def test_failed_tool_call_is_visible_in_the_trace(db):
    def handler(_args):
        raise ExecutionError("bad ref")

    make_registry(handler).call("echo", {"text": "hi"})
    run = repo.list_runs(kind="tool_call")[0]
    assert run.status == "failed" and "bad ref" in run.error


def test_inside_an_agent_run_it_becomes_a_span(db):
    with start_run("agent_task") as run:
        make_registry().call("echo", {"text": "hi"})
    spans = repo.get_spans(run.id)
    assert [(s.kind, s.name) for s in spans] == [("tool", "echo")]
    assert repo.list_runs(kind="tool_call") == []


def test_preview_is_validated_redacted_and_optional(db):
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            "echo",
            "Echo.",
            EchoArgs,
            lambda a: {},
            Risk.WRITE,
            preview=lambda a: f"would echo {a.text} token=abc123",
        )
    )
    out = reg.preview("echo", {"text": "hi"})
    assert out.startswith("would echo hi") and "abc123" not in out
    assert reg.preview("echo", {}) is None
    assert reg.preview("nope", {}) is None
    assert reg.preview("echo", {"text": "hi"}, allowed=set()) is None
    assert make_registry().preview("echo", {"text": "x"}) is None


def test_change_rejections_keep_code_retryability_and_hint(db):

    def handler(_args):
        raise ChangeRejectedError("static_check_failed", "bad file", True, "fix it")

    error = make_registry(handler).call("echo", {"text": "a"}).error
    assert (error.code, error.retryable, error.hint) == ("static_check_failed", True, "fix it")
