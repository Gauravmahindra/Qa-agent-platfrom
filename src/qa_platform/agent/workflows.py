"""A workflow: the steps are fixed in code. The model only writes the summary.

Compare with the agent: same goal for "run a suite and report", but no loop, no tool
choice, and nothing the model can get wrong except wording.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from qa_platform.agent.service import _as_text
from qa_platform.observability.tracer import start_run
from qa_platform.tools.registry import ToolRegistry

REPORT_PROMPT = (
    "You write short QA test-run reports. Use ONLY the JSON facts you are given. "
    "State the status and the counts, then each failing test with its message. Give a "
    "likely cause only when the failure detail supports it. If status is 'error', say the "
    "run itself broke and quote the note. Never invent tests, numbers or causes."
)


@dataclass
class WorkflowResult:
    run_id: str
    status: str
    report: str
    facts: dict[str, Any]


def run_and_report(
    registry: ToolRegistry,
    llm: Any,
    run_args: dict[str, Any],
    *,
    allowed: set[str] | None = None,
    max_details: int = 3,
) -> WorkflowResult:
    with start_run("workflow_run_report", input=run_args, tags=["workflow"]) as run:
        outcome = registry.call("run_tests", run_args, allowed)  # step 1
        if not outcome.ok:
            assert outcome.error is not None
            result = WorkflowResult(
                run.id, "error", f"Could not run tests: {outcome.error.message}", {}
            )
        else:
            summary = outcome.data
            details = []
            for failure in summary.get("failures", [])[:max_details]:  # step 2
                args = {"run_id": summary["run_id"], "nodeid": failure["test"]}
                detail = registry.call("get_run_result", args, allowed)
                details.append(
                    detail.data
                    if detail.ok
                    else {"test": failure["test"], "error": detail.error.message}
                )
            facts = {"summary": summary, "failure_details": details}
            reply = llm.invoke(
                [  # step 3
                    SystemMessage(content=REPORT_PROMPT),
                    HumanMessage(content=json.dumps(facts, default=str)),
                ]
            )
            result = WorkflowResult(run.id, summary["status"], _as_text(reply.content), facts)
        run.set_output({"status": result.status, "report": result.report[:500]})
    return result
