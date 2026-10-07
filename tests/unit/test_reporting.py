import json
from datetime import UTC, datetime, timedelta

import pytest

from qa_platform.agent.service import AgentResult
from qa_platform.observability.tracer import span, start_run
from qa_platform.reporting.collect import collect, load_eval_reports, summarize_executions
from qa_platform.reporting.render import build_sections, to_html, to_markdown, verdict
from qa_platform.storage import repository as repo

pytestmark = pytest.mark.unit


def eval_report(suite, passed=True, failing=None, warnings=None):
    gate = [
        {
            "metric": "m",
            "mean": 0.9,
            "n": 3,
            "pass_rate": 1.0,
            "case_min": 0.5,
            "mean_min": 0.8,
            "baseline": None,
            "status": "PASS" if passed else "FAIL",
            "note": "",
        }
    ]
    return {
        "suite": suite,
        "dataset": "d.jsonl",
        "dataset_version": "v1",
        "config": {"llm": "ollama/x", "judge": "ollama/x", "git_sha": "abc"},
        "passed": passed,
        "means": {"m": 0.9},
        "gate": gate,
        "warnings": warnings or [],
        "failing_cases": failing or [],
        "cases": [{}, {}],
    }


def write(root, name, data):
    (root / name).write_text(json.dumps(data), encoding="utf-8")


def test_the_newest_report_per_suite_wins_and_corrupt_files_are_skipped(tmp_path):
    write(tmp_path, "rag-20261001-100000.json", eval_report("rag", passed=False))
    write(tmp_path, "rag-20261002-100000.json", eval_report("rag", passed=True))
    (tmp_path / "rag-20261003-100000.json").write_text("{broken")
    reports = load_eval_reports(tmp_path)
    assert reports["rag"]["passed"] is True and reports["rag"]["_file"].startswith("rag-20261002")
    assert load_eval_reports(tmp_path / "missing") == {}


def test_verdict_rules(db, tmp_path):
    assert verdict(collect(24, tmp_path)) == "NO DATA"
    write(tmp_path, "rag-1.json", eval_report("rag"))
    assert verdict(collect(24, tmp_path)) == "PASSED"
    write(tmp_path, "agent-1.json", eval_report("agent", passed=False))
    assert verdict(collect(24, tmp_path)) == "FAILED"


def test_failed_tool_calls_come_from_spans_and_agent_runs_but_not_human_rejections(db, tmp_path):
    with pytest.raises(RuntimeError), start_run("misc"), span("tool", "run_tests"):
        raise RuntimeError("boom")
    with start_run("agent_task") as run:
        run.set_output(
            {"failed_calls": ["run_tests:invalid_arguments", "apply_change:rejected_by_human"]}
        )
    rows = collect(24, tmp_path).tool_failures
    seen = {(r["tool"], r["reason"], r["source"]) for r in rows}
    assert ("run_tests", "RuntimeError: boom", "span") in seen
    assert ("run_tests", "invalid_arguments", "agent") in seen
    assert not any(r["reason"] == "rejected_by_human" for r in rows)


def test_agent_results_expose_their_failed_calls():
    calls = [
        {"tool": "echo", "args": {}, "ok": False, "error_code": "invalid_arguments"},
        {"tool": "echo", "args": {}, "ok": True, "error_code": None},
    ]
    result = AgentResult("r", "t", "completed", "a", 1, None, calls)
    assert result.brief()["failed_calls"] == ["echo:invalid_arguments"]


def test_execution_summary_and_llm_usage(db, tmp_path):
    with start_run("test_execution") as run:
        run.set_output({"status": "failed", "failed_tests": ["tests/ui/test_a.py::test_x"]})
    with start_run("test_execution") as run:
        run.set_output({"status": "passed", "failed_tests": []})
    runs = repo.runs_since(datetime.now(UTC) - timedelta(hours=1), kinds=("test_execution",))
    summary = summarize_executions(runs)
    assert summary["runs"] == 2 and summary["by_status"] == {"failed": 1, "passed": 1}
    assert summary["recent_failures"][0]["failed_tests"] == ["tests/ui/test_a.py::test_x"]
    assert collect(24, tmp_path).llm_usage["calls"] == 0


def test_markdown_and_html_render_every_section_and_escape_text(db, tmp_path):
    write(
        tmp_path,
        "rag-1.json",
        eval_report(
            "rag",
            passed=False,
            failing=["c1: m=0.20 (<script>alert(1)</script>)"],
            warnings=["baseline recorded on another dataset"],
        ),
    )
    data = collect(24, tmp_path)
    sections = build_sections(data)
    markdown, page = to_markdown(data, sections), to_html(data, sections)
    for needle in (
        "Quality report: FAILED",
        "RAG answer evaluation",
        "not run",
        "Cases below their threshold",
        "Failed tool calls",
        "LLM usage",
    ):
        assert needle in markdown
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;" in page
    assert page.startswith("<!doctype html>")
