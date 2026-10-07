"""Runs suites, applies gates, stores results and writes reports."""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from qa_platform.agent import graph as agent_graph
from qa_platform.core.settings import get_settings
from qa_platform.evaluation import datasets as ds
from qa_platform.evaluation.gates import (
    GateReport,
    evaluate_gate,
    load_baseline,
    load_thresholds,
    save_baseline,
)
from qa_platform.evaluation.models import SuiteResult
from qa_platform.evaluation.paths import ROOT
from qa_platform.evaluation.report import write_report
from qa_platform.observability.tracer import safe_call, start_run
from qa_platform.storage import repository as repo

SUITES = ("execution", "calibration", "retrieval", "rag", "agent", "feedback", "generation")
DEFAULT_ALL = ("execution", "calibration", "retrieval", "rag", "agent", "feedback")
JUDGE_METRICS = frozenset({"faithfulness", "answer_relevancy", "answer_correctness", "judge_ok"})


@dataclass(frozen=True)
class EvalOptions:
    limit: int | None = None
    ids: frozenset[str] | None = None
    judge: bool = True
    judge_trusted: bool = True
    k: int = 5
    update_baseline: bool = False


def _select(cases: list[Any], opts: EvalOptions) -> list[Any]:
    if opts.ids:
        cases = [c for c in cases if c.id in opts.ids]
    return cases[: opts.limit] if opts.limit else cases


def platform_git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def eval_config() -> dict[str, Any]:
    s = get_settings()
    return {
        "llm": f"{s.llm_provider}/{s.llm_model}",
        "judge": f"{s.judge_provider or s.llm_provider}/{s.judge_model or s.llm_model}",
        "embedding": f"{s.embedding_provider}/{s.embedding_model}",
        "chunking": f"{s.chunk_size}/{s.chunk_overlap}",
        "top_k": s.retrieval_top_k,
        "rerank": s.rerank_provider,
        "rag_prompt": s.rag_prompt,
        "agent_prompt": getattr(agent_graph, "PROMPT_NAME", "?"),
        "git_sha": platform_git_sha(),
    }


def _execute(name: str, opts: EvalOptions) -> SuiteResult:
    from qa_platform.gateway.llm import get_chat_model

    if name == "execution":
        from qa_platform.evaluation.execution_eval import (
            build_golden_repo,
            make_execution_service,
            run_execution,
        )

        dataset, cases = ds.load_execution_cases()
        with tempfile.TemporaryDirectory(prefix="qap-golden-") as tmp:
            work = Path(tmp)
            service = make_execution_service(build_golden_repo(work), work)
            return run_execution(dataset, _select(cases, opts), service)
    if name == "calibration":
        from qa_platform.evaluation.calibration import run_calibration
        from qa_platform.evaluation.metrics.judge import Judge

        dataset, cases = ds.load_calibration_cases()
        return run_calibration(Judge(get_chat_model("judge")), dataset, _select(cases, opts))
    if name == "retrieval":
        from qa_platform.evaluation.retrieval_eval import run_retrieval
        from qa_platform.knowledge.factory import get_retriever

        dataset, cases = ds.load_rag_cases()
        return run_retrieval(dataset, _select(cases, opts), get_retriever(), opts.k)
    if name == "rag":
        from qa_platform.evaluation.metrics.judge import Judge
        from qa_platform.evaluation.rag_eval import run_rag
        from qa_platform.knowledge.factory import get_rag_service

        dataset, cases = ds.load_rag_cases()
        judge = Judge(get_chat_model("judge")) if opts.judge else None
        return run_rag(dataset, _select(cases, opts), get_rag_service(), judge)
    if name == "agent":
        from qa_platform.evaluation.agent_eval import make_service_factory, run_agent

        dataset, cases = ds.load_agent_cases()
        factory = make_service_factory(get_chat_model())
        return run_agent(dataset, _select(cases, opts), factory)

    if name == "feedback":
        from qa_platform.evaluation.feedback_eval import run_feedback
        from qa_platform.knowledge.factory import get_rag_service, get_retriever

        dataset, cases = ds.load_feedback_cases()
        return run_feedback(dataset, _select(cases, opts), get_retriever(), get_rag_service())

    from qa_platform.agent.factory import get_agent_service
    from qa_platform.evaluation.generation_eval import run_generation

    dataset, cases = ds.load_generation_cases()
    return run_generation(
        dataset, _select(cases, opts), get_agent_service(), get_settings().proposals_dir.resolve()
    )


def _persist(result: SuiteResult, limits: dict[str, Any], gate: GateReport) -> None:
    eval_id = safe_call(
        repo.create_eval_run,
        result.suite,
        result.dataset,
        result.dataset_version,
        result.config.get("git_sha"),
        result.config,
    )
    if eval_id is None:
        return
    rows = []
    for case in result.cases:
        for m in case.metrics:
            if m.score is None:
                continue
            th = limits.get(m.name)
            rows.append(
                {
                    "case_id": case.case_id,
                    "metric": m.name,
                    "score": m.score,
                    "threshold": th.case_min if th else None,
                    "passed": (m.score >= th.case_min) if th else True,
                    "reason": m.reason,
                    "details": None,
                }
            )
    safe_call(repo.add_eval_results, eval_id, rows)
    safe_call(repo.finish_eval_run, eval_id, "passed" if gate.passed else "failed")


def run_suite(name: str, opts: EvalOptions | None = None) -> tuple[SuiteResult, GateReport]:
    opts = opts or EvalOptions()
    thresholds, tolerance = load_thresholds()
    limits = thresholds.get(name, {})
    with start_run("eval", input={"suite": name, "limit": opts.limit}, tags=["eval", name]) as run:
        result = _execute(name, opts)
        result.config.update(eval_config())
        ignore = frozenset() if opts.judge_trusted else JUDGE_METRICS
        gate = evaluate_gate(
            result, limits, tolerance=tolerance, baseline=load_baseline(name), ignore=ignore
        )
        _persist(result, limits, gate)
        report_path = write_report(result, gate)
        if opts.update_baseline and gate.passed:
            save_baseline(result)
        run.set_output(
            {
                "suite": name,
                "passed": gate.passed,
                "report": str(report_path),
                "means": {k: round(v, 3) for k, v in result.means().items()},
            }
        )
    return result, gate


def run_all(opts: EvalOptions) -> list[tuple[SuiteResult, GateReport]]:
    outcomes: list[tuple[SuiteResult, GateReport]] = []
    trusted = opts.judge_trusted
    for name in DEFAULT_ALL:
        if name == "calibration" and not opts.judge:
            continue
        result, gate = run_suite(name, replace(opts, judge_trusted=trusted))
        outcomes.append((result, gate))
        if name == "calibration":
            trusted = trusted and gate.passed  # an untrusted judge never gates the build
        if name == "feedback" and not ds.feedback_file_has_cases():
            continue
    return outcomes
