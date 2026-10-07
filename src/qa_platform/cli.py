"""qa-platform CLI:  doctor | init-db | demo | runs | trace <run_id>"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

from qa_platform.agent.factory import SKILLS, get_agent_service
from qa_platform.agent.service import AgentResult
from qa_platform.agent.workflows import run_and_report
from qa_platform.core.errors import (
    EvaluationError,  # noqa: F401  (if not imported yet)
    QAPlatformError,
)
from qa_platform.core.logging import configure_logging
from qa_platform.core.settings import get_settings
from qa_platform.execution.factory import get_change_service, get_execution_service
from qa_platform.execution.models import RunSpec
from qa_platform.execution.spec import BROWSERS, SHOTS, SUITES
from qa_platform.gateway.llm import get_chat_model, get_embeddings
from qa_platform.knowledge.factory import get_rag_service, get_retriever, get_store
from qa_platform.knowledge.ingest import ingest
from qa_platform.knowledge.models import RetrievedChunk
from qa_platform.learning.check import run_comparison
from qa_platform.learning.stacks import build_knowledge_stacks, build_prompt_stacks
from qa_platform.observability.tracer import span, start_run
from qa_platform.storage import repository as repo
from qa_platform.storage.db import init_db
from qa_platform.tools.factory import get_registry


def _model_installed(wanted: str, installed: list[str]) -> bool:
    return any(wanted == n or (":" not in wanted and n.split(":")[0] == wanted) for n in installed)


def _check_ollama(models: list[str]) -> list[str]:
    s = get_settings()
    try:
        tags = httpx.get(f"{s.ollama_base_url}/api/tags", timeout=5).json()
    except Exception as exc:
        return [f"Ollama not reachable at {s.ollama_base_url} ({exc}). Run: ollama serve"]
    installed = [m["name"] for m in tags.get("models", [])]
    return [
        f"Model '{w}' not pulled. Run: ollama pull {w}"
        for w in models
        if not _model_installed(w, installed)
    ]


def doctor() -> int:
    s = get_settings()
    print(
        f"env={s.env}  llm={s.llm_provider}/{s.llm_model}  "
        f"judge={s.judge_provider or s.llm_provider}/{s.judge_model or s.llm_model}  "
        f"embeddings={s.embedding_provider}/{s.embedding_model}"
    )

    problems: list[str] = []
    try:
        init_db()
        print(f"database : ok ({s.database_url})")
    except Exception as exc:
        problems.append(f"Database problem ({s.database_url}): {exc}")

    try:
        print(f"knowledge: {get_store().count()} chunks indexed")
    except Exception as exc:
        problems.append(f"Vector store problem: {exc}")

    problems += _check_target()

    if "ollama" in (s.llm_provider, s.judge_provider, s.embedding_provider):
        needed = [s.embedding_model] if s.embedding_provider == "ollama" else []
        if s.llm_provider == "ollama":
            needed.append(s.llm_model)
        problems += _check_ollama(needed)
    if problems:
        print("\nProblems found:")
        for p in problems:
            print(f"  - {p}")
        return 1

    start = time.perf_counter()
    reply = get_chat_model().invoke("Reply with exactly one word: OK")
    print(f"chat     : {reply.content!r} ({time.perf_counter() - start:.1f}s)")
    print(f"embedding: {len(get_embeddings().embed_query('login test case'))} dimensions")
    print("\nAll checks passed.")
    return 0


def print_trace(run_id_prefix: str) -> int:
    run = repo.find_run(run_id_prefix)
    if run is None:
        print(f"No run found starting with '{run_id_prefix}'")
        return 1
    spans = repo.get_spans(run.id)
    print(
        f"run {run.id[:8]}  {run.kind}  {run.status}  {run.duration_ms or 0:.0f}ms"
        f"  config={run.config}"
    )
    if run.error:
        print(f"  error: {run.error}")

    ids = {s.id for s in spans}
    children: dict[str | None, list] = {}
    for s in spans:
        parent = s.parent_id if s.parent_id in ids else None
        children.setdefault(parent, []).append(s)

    def walk(parent: str | None, depth: int) -> None:
        for s in sorted(children.get(parent, []), key=lambda x: x.started_at):
            tokens = f" tokens={s.tokens_in}->{s.tokens_out}" if s.tokens_in is not None else ""
            err = f"  ERROR: {s.error}" if s.error else ""
            print(
                f"{'  ' * (depth + 1)}- [{s.kind}] {s.name} {s.status} "
                f"{s.duration_ms or 0:.0f}ms{tokens}{err}"
            )
            walk(s.id, depth + 1)

    walk(None, 0)
    return 0


def demo() -> int:
    """One traced run: a fake tool call (with a secret to prove redaction) plus a real LLM call."""
    init_db()
    fake_input = {"query": "http codes", "api_key": "sk-supersecretvalue1234567890"}
    with start_run("demo", input={"question": "status code for not found?"}, tags=["demo"]) as run:
        with span("tool", "fake_lookup", input=fake_input) as sp:
            sp.set_output({"hits": 3})
        answer = get_chat_model().invoke(
            "Which HTTP status code means 'not found'? Answer in one sentence."
        )
        run.set_output({"answer": answer.content})
    print(f"Answer: {answer.content}\n")
    return print_trace(run.id)


def list_runs(limit: int) -> int:
    for r in repo.list_runs(limit):
        print(
            f"{r.id[:8]}  {r.kind:<12} {r.status:<10} {r.duration_ms or 0:>8.0f}ms  "
            f"{r.started_at:%Y-%m-%d %H:%M:%S}"
        )
    return 0


def cmd_ingest(rebuild: bool) -> int:
    s = get_settings()
    report = ingest(
        get_store(),
        s.knowledge_dir,
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
        rebuild=rebuild,
    )
    print(f"indexed : {report.indexed}  ({report.chunks} chunks)")
    print(f"skipped : {report.skipped}  (unchanged)")
    print(f"removed : {report.removed}")
    print(f"total   : {get_store().count()} chunks in {get_store().collection}")
    return 0


def _print_chunks(chunks: list[RetrievedChunk]) -> None:
    for i, c in enumerate(chunks, start=1):
        dense = f"dense#{c.dense_rank}({c.dense_score:.2f})" if c.dense_rank else "dense -"
        keyword = f"kw#{c.keyword_rank}" if c.keyword_rank else "kw -"
        print(f"[{i}] fused={c.score:.4f}  {dense}  {keyword}  {c.source} > {c.heading}")
        print(f"    {c.text[:160].replace(chr(10), ' ')}")


def cmd_search(query: str, top_k: int, source_type: str | None) -> int:
    chunks = get_retriever().retrieve(query, top_k, source_type)
    if not chunks:
        print("No results. Did you run: python -m qa_platform.cli ingest ?")
        return 1
    _print_chunks(chunks)
    return 0


def cmd_ask(question: str, top_k: int | None, source_type: str | None) -> int:
    init_db()
    result = get_rag_service().ask(question, top_k, source_type)
    print(f"\n{result.answer}\n")
    for c in result.citations:
        print(f"  [{c.index}] {c.source} > {c.heading}")
    for w in result.warnings:
        print(f"  WARNING: {w}")
    print(f"\nabstained={result.abstained}  run_id={result.run_id[:8]}")
    print(f"inspect: python -m qa_platform.cli trace {result.run_id[:8]}")
    return 0


def cmd_serve(host: str, port: int) -> int:
    import uvicorn

    uvicorn.run("qa_platform.api.app:app", host=host, port=port)
    return 0


def _check_target() -> list[str]:
    if not get_settings().target_repo:
        return ["QAP_TARGET_REPO is not set (needed from Phase 4)"]
    try:
        service = get_execution_service()
        service.workspaces.ensure_repo()
    except QAPlatformError as exc:
        return [str(exc)]
    probe = subprocess.run(
        [str(service.python), "-c", "import pytest, playwright"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if probe.returncode != 0:
        return [f"Target python cannot import pytest/playwright: {probe.stderr.strip()[-200:]}"]
    print(f"target   : {service.repo} (python: {service.python})")
    return []


def cmd_run_tests(args: argparse.Namespace) -> int:
    spec = RunSpec(
        target=args.target,
        suite=args.suite,
        env=args.env,
        browser=args.browser,
        shots=args.shots,
        common_cases=args.common_cases,
        workers=args.workers,
        keyword=args.keyword,
        ref=args.ref,
    )
    result = get_execution_service().run_tests(spec)
    print(result.summary())
    print(f"\nrun_id={result.run_id}")
    print(f"files : .data/runs/{result.run_id}/  (result.json, junit.xml, logs, artifacts)")
    return 0 if result.status == "passed" else 1


def cmd_results(run_id: str) -> int:
    data = get_execution_service().get_result(run_id)
    if data is None:
        print(f"No result for run id {run_id}")
        return 1
    print(json.dumps(data, indent=2)[:6000])
    return 0


def cmd_tools() -> int:
    for spec in get_registry().specs():
        summary = spec.description.strip().split("\n")[0]
        print(f"{spec.name:<18} [{spec.risk.value}]  {summary}")
    return 0


def cmd_call_tool(name: str, raw_args: str) -> int:
    """Calls a tool exactly as an agent or MCP client would. For debugging."""
    try:
        arguments = json.loads(raw_args)
    except ValueError as exc:
        print(f"--args must be valid JSON: {exc}", file=sys.stderr)
        return 2
    result = get_registry().call(name, arguments)
    text = result.to_json(get_settings().tool_output_max_chars)
    print(json.dumps(json.loads(text), indent=2, ensure_ascii=False))
    return 0 if result.ok else 1


def _print_agent_result(result: AgentResult) -> None:
    for call in result.tool_calls:
        mark = "ok " if call["ok"] else f"ERR({call['error_code']})"
        print(f"  tool {call['tool']:<16} {mark}  {json.dumps(call['args'])[:100]}")
    print(f"\n{result.answer}\n")
    print(f"status={result.status} steps={result.steps} stop_reason={result.stop_reason}")
    print(
        f"thread={result.thread_id}  inspect: python -m qa_platform.cli trace {result.run_id[:8]}"
    )


def _ask_human(pending: dict, auto_yes: bool) -> tuple[bool, str | None]:
    print("\nApproval needed. The agent wants to run:")
    for call in pending.get("calls", []):
        print(f"  {call['tool']}  {json.dumps(call['args'])}")
        if call.get("preview"):
            print("\n" + call["preview"] + "\n")
    if auto_yes:
        return True, "auto-approved with --yes"
    try:
        answer = input("Approve? [y/N] ").strip().lower()
    except EOFError:
        answer = ""
    return answer in ("y", "yes"), None if answer in ("y", "yes") else "rejected in terminal"


def cmd_agent(task: str, thread_id: str | None, auto_yes: bool, skill: str | None) -> int:
    service = get_agent_service()
    result = service.run(task, thread_id, skill)
    while result.status == "awaiting_approval" and result.pending_approval:
        approve, reason = _ask_human(result.pending_approval, auto_yes)
        result = service.resume(result.thread_id, approve, reason)
    _print_agent_result(result)
    return 0 if result.status == "completed" else 1


def cmd_proposal(proposal_id: str) -> int:
    print(get_change_service().preview(proposal_id))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    run_args = {
        k: v for k, v in {"target": args.target, "suite": args.suite, "env": args.env}.items() if v
    }
    result = run_and_report(get_registry(), get_chat_model(), run_args)
    print(f"{result.report}\n\nstatus={result.status}  run={result.run_id[:8]}")
    return 0 if result.status == "passed" else 1


def cmd_eval(args: argparse.Namespace) -> int:
    from qa_platform.evaluation.orchestrator import EvalOptions, run_all, run_suite
    from qa_platform.evaluation.report import render

    ids = frozenset(i.strip() for i in args.ids.split(",") if i.strip()) if args.ids else None
    opts = EvalOptions(
        limit=args.limit,
        ids=ids,
        judge=not args.no_judge,
        k=args.k,
        update_baseline=args.update_baseline,
    )
    outcomes = run_all(opts) if args.suite == "all" else [run_suite(args.suite, opts)]
    for result, gate in outcomes:
        print(render(result, gate), end="\n\n")
    failed = [r.suite for r, g in outcomes if not g.passed]
    print("GATES: " + ("all passed" if not failed else f"FAILED: {failed}"))
    return 1 if (args.gate and failed) else 0


def cmd_feedback_add(args: argparse.Namespace) -> int:
    run = repo.find_run(args.run_id)
    if run is None:
        print(f"No run found starting with '{args.run_id}'")
        return 1
    if args.rating == "correct" and not (args.correction or "").strip():
        print("rating 'correct' needs --correction", file=sys.stderr)
        return 2
    fid = repo.add_feedback(run.id, args.rating, args.comment, args.correction)
    print(f"feedback {fid[:12]} saved as pending (run {run.id[:8]}, {run.kind})")
    return 0


def _print_feedback(info: dict) -> None:
    print(
        f"feedback {info['feedback_id'][:12]}  rating={info['rating']}  "
        f"review={info['review_status']}  run={info['run_kind']}"
    )
    for key in ("question", "task"):
        if info.get(key):
            print(f"  {key}: {info[key]}")
    if info.get("answer"):
        print(f"  answer: {str(info['answer'])[:300]}")
    if info.get("retrieved"):
        print("  retrieved: " + "; ".join(info["retrieved"]))
    if info.get("tools"):
        print(f"  tools: {info['tools']}")
    for key in ("comment", "correction"):
        if info.get(key):
            print(f"  {key}: {info[key]}")


def cmd_learn(args: argparse.Namespace) -> int:
    from qa_platform.core.prompts import load_prompt
    from qa_platform.evaluation import datasets as ds
    from qa_platform.knowledge.rag import NO_ANSWER
    from qa_platform.learning.artifacts import parse_must_include
    from qa_platform.learning.factory import get_learning_service

    svc = get_learning_service()
    s = get_settings()
    cmd = args.learn_cmd

    def existing_rows() -> list:
        return ds.load_feedback_cases()[1]

    if cmd == "pending":
        rows = repo.list_feedback("pending")
        for fb in rows:
            _print_feedback(svc.describe(fb.id))
            print()
        print(f"{len(rows)} pending")
        return 0
    if cmd == "show":
        _print_feedback(svc.describe(args.feedback_id))
        return 0
    if cmd == "review":
        fb = svc.review(args.feedback_id, approve=args.approve)
        print(f"feedback {fb.id[:12]} is now {fb.review_status}")
        return 0
    if cmd == "stage":
        ids = svc.stage(
            args.feedback_id,
            knowledge=args.knowledge,
            regression=args.regression,
            example=args.example,
            skill=args.skill,
            must_include=parse_must_include(args.must_include),
            expect=args.expect,
            source=args.source,
            contains=args.contains,
            forbid=tuple(args.forbid or ()),
        )
        print("staged: " + ", ".join(i[:8] for i in ids))
        print("next: python -m qa_platform.cli learn check   (add --with-rag for abstain rows)")
        return 0
    if cmd == "status":
        items = svc.staged()
        for item in items:
            what = (
                item.payload.get("path")
                or item.payload.get("row", {}).get("id")
                or item.payload.get("task")
            )
            print(f"{item.id[:8]}  {item.action:<11} feedback={item.feedback_id[:8]}  {what}")
        print(f"{len(items)} staged, set hash {svc.staged_hash()[:8]}")
        return 0
    if cmd == "check":
        tolerance = args.tolerance if args.tolerance is not None else s.learning_tolerance
        report = svc.check(
            lambda: build_knowledge_stacks(svc.staged_docs(), args.with_rag),
            golden=ds.load_rag_cases()[1],
            existing=existing_rows(),
            with_rag=args.with_rag,
            tolerance=tolerance,
        )
        print(report.render())
        return 0 if report.passed else 1
    if cmd == "release":
        done = svc.release()
        print(f"released: {done}")
        print("now: git add knowledge_base/learned datasets && git commit")
        print(
            "then: python -m qa_platform.cli eval feedback && "
            "python -m qa_platform.cli eval all --update-baseline"
        )
        return 0
    if cmd == "unstage":
        svc.unstage(args.item_id)
        print("unstaged")
        return 0
    if cmd == "rollback":
        print(f"rolled back a {svc.rollback(args.item_id)} item")
        return 0
    if cmd == "trend":
        rows = repo.eval_trend(args.suite, args.metric)
        for started, sha, avg in rows:
            print(f"{started:%Y-%m-%d %H:%M}  {sha or '-':<9} {avg:.3f}")
        if not rows:
            print("No eval runs for that suite/metric yet.")
        return 0
    # ab-prompt
    if NO_ANSWER not in " ".join(load_prompt(args.prompt).split()):
        print("The prompt must contain the exact refusal sentence from rag.py", file=sys.stderr)
        return 2
    tolerance = args.tolerance if args.tolerance is not None else s.learning_tolerance
    report = run_comparison(
        lambda: build_prompt_stacks(args.prompt),
        golden=ds.load_rag_cases()[1],
        existing=existing_rows(),
        staged=[],
        with_rag=True,
        tolerance=tolerance,
    )
    print(report.render())
    if report.passed:
        print(
            f"\nTo adopt: set QAP_RAG_PROMPT={args.prompt} in .env, then "
            "`eval all --update-baseline` and commit."
        )
    return 0 if report.passed else 1


def cmd_migrate(check: bool, stamp: bool) -> int:
    from qa_platform.storage.migrate import (
        current_revision,
        head_revision,
        is_current,
        stamp_head,
        upgrade_to_head,
    )

    if check:
        ok = is_current()
        print(
            f"database revision {current_revision()}, code expects {head_revision()}: "
            f"{'ok' if ok else 'OUT OF DATE'}"
        )
        return 0 if ok else 1
    if stamp:
        stamp_head()
        print(f"database stamped at revision {current_revision()}")
        return 0
    upgrade_to_head()
    print(f"database is at revision {current_revision()}")
    return 0


def cmd_quality_report(args: argparse.Namespace) -> int:
    from qa_platform.reporting.collect import collect
    from qa_platform.reporting.render import build_sections, to_html, to_markdown, verdict

    data = collect(args.since_hours)
    sections = build_sections(data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "quality-report.md").write_text(to_markdown(data, sections), encoding="utf-8")
    (out / "quality-report.html").write_text(to_html(data, sections), encoding="utf-8")
    result = verdict(data)
    print(f"quality report: {result}  ->  {out / 'quality-report.md'}  and  .html")
    return 1 if (args.fail_on_gate and result == "FAILED") else 0


def main() -> int:
    configure_logging()
    parser = argparse.ArgumentParser(prog="qa-platform")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("doctor", "init-db", "demo"):
        sub.add_parser(name)
    runs = sub.add_parser("runs")
    runs.add_argument("--limit", type=int, default=20)
    trace = sub.add_parser("trace")
    trace.add_argument("run_id", help="full id or the first characters")

    ing = sub.add_parser("ingest")
    ing.add_argument("--rebuild", action="store_true", help="drop the index and rebuild")
    for name in ("search", "ask"):
        p = sub.add_parser(name)
        p.add_argument("text")
        p.add_argument("--top-k", type=int, default=None)
        p.add_argument(
            "--type", dest="source_type", default=None, help="requirements | testcases | framework"
        )
    serve = sub.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    rt = sub.add_parser("run-tests", help="run the target repo's tests in a sandbox")
    rt.add_argument("--target", choices=["ui", "api", "all"], default="ui")
    rt.add_argument("--suite", choices=SUITES, default="smoke")
    rt.add_argument("--env", default=None)
    rt.add_argument("--browser", choices=BROWSERS, default="chromium")
    rt.add_argument("--shots", choices=SHOTS, default="failure")
    rt.add_argument("--common-cases", action="store_true")
    rt.add_argument("--workers", type=int, default=1)
    rt.add_argument("--keyword", default=None)
    rt.add_argument("--ref", default=None)
    res = sub.add_parser("results")
    res.add_argument("run_id")

    sub.add_parser("tools", help="list the tools exposed to agents and MCP clients")
    ct = sub.add_parser("call-tool", help="call one tool directly (debugging)")
    ct.add_argument("name")
    ct.add_argument("--args", default="{}", help="JSON object with the tool arguments")

    ag = sub.add_parser("agent", help="give the agent a task")
    ag.add_argument("text")
    ag.add_argument("--thread", default=None, help="continue an earlier conversation")
    ag.add_argument("--yes", action="store_true", help="auto-approve (testing only)")
    rp = sub.add_parser("report", help="workflow: run a suite and write a report")
    rp.add_argument("--target", choices=["ui", "api", "all"], default="ui")
    rp.add_argument("--suite", choices=SUITES, default="smoke")
    rp.add_argument("--env", default=None)

    ag.add_argument("--skill", choices=SKILLS, default=None, help="use a task playbook")
    pr = sub.add_parser("proposal", help="show a stored change proposal")
    pr.add_argument("proposal_id")

    ev = sub.add_parser("eval", help="run an evaluation suite and check its quality gates")
    ev.add_argument(
        "suite",
        choices=[
            "execution",
            "calibration",
            "retrieval",
            "rag",
            "agent",
            "generation",
            "feedback",
            "all",
        ],
    )

    ev.add_argument("--limit", type=int, default=None)
    ev.add_argument("--ids", default=None, help="comma-separated case ids")
    ev.add_argument("--no-judge", action="store_true", help="skip LLM-judge metrics")
    ev.add_argument("--k", type=int, default=5, help="retrieval depth")
    ev.add_argument("--gate", action="store_true", help="exit 1 when a gate fails")
    ev.add_argument(
        "--update-baseline",
        action="store_true",
        help="save the means as the new baseline (only if gates pass)",
    )

    fa = sub.add_parser("feedback-add", help="record feedback on a run (starts as pending)")
    fa.add_argument("run_id")
    fa.add_argument("--rating", choices=["accept", "reject", "correct"], required=True)
    fa.add_argument("--comment", default=None)
    fa.add_argument("--correction", default=None)

    lr = sub.add_parser("learn", help="review feedback, then stage, check and release it")
    ls = lr.add_subparsers(dest="learn_cmd", required=True)
    ls.add_parser("pending")
    ls.add_parser("status")
    ls.add_parser("release")
    ls.add_parser("show").add_argument("feedback_id")
    rv = ls.add_parser("review")
    rv.add_argument("feedback_id")
    grp = rv.add_mutually_exclusive_group(required=True)
    grp.add_argument("--approve", action="store_true")
    grp.add_argument("--reject", action="store_true")
    st = ls.add_parser("stage")
    st.add_argument("feedback_id")
    st.add_argument("--knowledge", action="store_true")
    st.add_argument("--regression", action="store_true")
    st.add_argument("--example", action="store_true")
    st.add_argument("--skill", default=None)
    st.add_argument("--must-include", default=None, help="'8 percent|8%%;tax' (; = AND, | = OR)")
    st.add_argument("--expect", choices=["answer", "abstain"], default="answer")
    st.add_argument("--source", default=None)
    st.add_argument("--contains", default=None)
    st.add_argument("--forbid", action="append", default=None)
    ck = ls.add_parser("check")
    ck.add_argument("--with-rag", action="store_true")
    ck.add_argument("--tolerance", type=float, default=None)
    ls.add_parser("unstage").add_argument("item_id")
    ls.add_parser("rollback").add_argument("item_id")
    tr = ls.add_parser("trend")
    tr.add_argument("suite")
    tr.add_argument("metric")
    ab = ls.add_parser("ab-prompt")
    ab.add_argument("prompt", help="e.g. rag_answer.v2")
    ab.add_argument("--tolerance", type=float, default=None)

    mg = sub.add_parser("migrate", help="apply database migrations")
    mg.add_argument("--check", action="store_true", help="exit 1 when the schema is out of date")
    mg.add_argument(
        "--stamp",
        action="store_true",
        help="mark an existing database as current without changing it",
    )
    qr = sub.add_parser("quality-report", help="write reports/quality-report.md and .html")
    qr.add_argument("--since-hours", type=int, default=24)
    qr.add_argument("--out", default="reports")
    qr.add_argument("--fail-on-gate", action="store_true")

    args = parser.parse_args()

    try:
        if args.command == "doctor":
            return doctor()

        if args.command == "serve":
            return cmd_serve(args.host, args.port)
        if args.command == "migrate":
                    return cmd_migrate(args.check, args.stamp)
        init_db()
        if args.command == "init-db":
            print(f"Tables ready in {get_settings().database_url}")
            return 0
        if args.command == "quality-report":
            return cmd_quality_report(args)

        if args.command == "demo":
            return demo()
        if args.command == "runs":
            return list_runs(args.limit)
        if args.command == "trace":
            return print_trace(args.run_id)
        if args.command == "ingest":
            return cmd_ingest(args.rebuild)
        if args.command == "search":
            return cmd_search(args.text, args.top_k or 5, args.source_type)
        if args.command == "ask":
            return cmd_ask(args.text, args.top_k, args.source_type)

        if args.command == "run-tests":
            return cmd_run_tests(args)
        if args.command == "results":
            return cmd_results(args.run_id)

        if args.command == "tools":
            return cmd_tools()
        if args.command == "call-tool":
            return cmd_call_tool(args.name, args.args)

        if args.command == "agent":
            return cmd_agent(args.text, args.thread, args.yes)
        if args.command == "report":
            return cmd_report(args)

        if args.command == "agent":
            return cmd_agent(args.text, args.thread, args.yes, args.skill)
        if args.command == "proposal":
            return cmd_proposal(args.proposal_id)

        if args.command == "eval":
            return cmd_eval(args)

        if args.command == "feedback-add":
            return cmd_feedback_add(args)
        if args.command == "learn":
            return cmd_learn(args)


    except QAPlatformError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
