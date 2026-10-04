import pytest
from pydantic import Field

from qa_platform.agent.workflows import run_and_report
from qa_platform.core.errors import ExecutionError
from qa_platform.tools.base import Risk, ToolArgs, ToolSpec
from qa_platform.tools.registry import ToolRegistry

pytestmark = pytest.mark.unit
RUN_ID = "a" * 32


class RunArgs(ToolArgs):
    suite: str = "smoke"


class DetailArgs(ToolArgs):
    run_id: str = Field(min_length=1)
    nodeid: str | None = None


def make_registry(run_handler):
    reg = ToolRegistry()
    reg.register(ToolSpec("run_tests", "Run.", RunArgs, run_handler, Risk.EXECUTE))
    reg.register(
        ToolSpec(
            "get_run_result",
            "Detail.",
            DetailArgs,
            lambda a: {"test": a.nodeid, "detail": "E assert 1 == 2"},
            Risk.READ,
        )
    )
    return reg


def failing_run(_args):
    return {
        "run_id": RUN_ID,
        "status": "failed",
        "total": 2,
        "passed": 1,
        "failed": 1,
        "failures": [{"test": "tests/ui/test_a.py::test_bad", "message": "assert 1 == 2"}],
    }


def test_workflow_gathers_facts_then_summarises_once(db, stub_llm):
    llm = stub_llm("1 of 2 failed: test_bad.")
    result = run_and_report(make_registry(failing_run), llm, {"suite": "smoke"})
    assert result.status == "failed" and result.report.startswith("1 of 2")
    assert len(llm.calls) == 1
    assert "E assert 1 == 2" in llm.calls[0][1].content  # failure detail reached the model
    assert result.facts["failure_details"][0]["test"].endswith("test_bad")


def test_workflow_does_not_call_the_model_when_the_run_itself_fails(db, stub_llm):
    def broken(_args):
        raise ExecutionError("bad ref")

    llm = stub_llm("unused")
    result = run_and_report(make_registry(broken), llm, {"suite": "smoke"})
    assert result.status == "error" and "bad ref" in result.report
    assert llm.calls == []
