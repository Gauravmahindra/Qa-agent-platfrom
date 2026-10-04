"""qa-platform CLI:  doctor | init-db | demo | runs | trace <run_id>"""

from __future__ import annotations

import argparse
import sys
import time

import httpx

from qa_platform.core.errors import QAPlatformError
from qa_platform.core.logging import configure_logging
from qa_platform.core.settings import get_settings
from qa_platform.gateway.llm import get_chat_model, get_embeddings
from qa_platform.knowledge.factory import get_rag_service, get_retriever, get_store
from qa_platform.knowledge.ingest import ingest
from qa_platform.knowledge.models import RetrievedChunk
from qa_platform.observability.tracer import span, start_run
from qa_platform.storage import repository as repo
from qa_platform.storage.db import init_db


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
    except QAPlatformError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
