"""qa-platform CLI:  doctor | init-db | demo | runs | trace <run_id>"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import httpx

from qa_platform.agent.factory import SKILLS, get_agent_service
from qa_platform.agent.service import AgentResult
from qa_platform.agent.workflows import run_and_report
from qa_platform.core.errors import QAPlatformError
from qa_platform.core.logging import configure_logging
from qa_platform.core.settings import get_settings
from qa_platform.execution.factory import get_change_service, get_execution_service
from qa_platform.execution.models import RunSpec
from qa_platform.execution.spec import BROWSERS, SHOTS, SUITES
from qa_platform.gateway.llm import get_chat_model, get_embeddings
from qa_platform.knowledge.factory import get_rag_service, get_retriever, get_store
from qa_platform.knowledge.ingest import ingest
from qa_platform.knowledge.models import RetrievedChunk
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
    args = parser.parse_args()

    try:
        if args.command == "doctor":
            return doctor()

        if args.command == "serve":
            return cmd_serve(args.host, args.port)
        init_db()
        if args.command == "init-db":
            print(f"Tables ready in {get_settings().database_url}")
            return 0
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

    except QAPlatformError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
