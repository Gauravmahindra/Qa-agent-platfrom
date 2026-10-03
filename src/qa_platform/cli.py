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


def main() -> int:
    configure_logging()
    parser = argparse.ArgumentParser(prog="qa-platform")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    sub.add_parser("init-db")
    sub.add_parser("demo")
    runs = sub.add_parser("runs")
    runs.add_argument("--limit", type=int, default=20)
    trace = sub.add_parser("trace")
    trace.add_argument("run_id", help="full id or the first characters")
    args = parser.parse_args()

    try:
        if args.command == "doctor":
            return doctor()
        if args.command == "init-db":
            init_db()
            print(f"Tables ready in {get_settings().database_url}")
            return 0
        if args.command == "demo":
            return demo()
        if args.command == "runs":
            init_db()
            return list_runs(args.limit)
        if args.command == "trace":
            init_db()
            return print_trace(args.run_id)
    except QAPlatformError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
