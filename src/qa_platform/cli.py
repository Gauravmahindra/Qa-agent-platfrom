"""python -m qa_platform.cli doctor   -> checks everything the platform needs."""
from __future__ import annotations

import argparse
import sys
import time

import httpx

from qa_platform.core.errors import QAPlatformError
from qa_platform.core.logging import configure_logging
from qa_platform.core.settings import get_settings
from qa_platform.gateway.llm import get_chat_model, get_embeddings


def _model_installed(wanted: str, installed: list[str]) -> bool:
    return any(wanted == n or (":" not in wanted and n.split(":")[0] == wanted) for n in installed)


def _check_ollama(models: list[str]) -> list[str]:
    s = get_settings()
    problems = []
    try:
        tags = httpx.get(f"{s.ollama_base_url}/api/tags", timeout=5).json()
    except Exception as exc:
        return [f"Ollama not reachable at {s.ollama_base_url} ({exc}). Run: ollama serve"]
    installed = [m["name"] for m in tags.get("models", [])]
    for wanted in models:
        if not _model_installed(wanted, installed):
            problems.append(f"Model '{wanted}' not pulled. Run: ollama pull {wanted}")
    return problems


def doctor() -> int:
    s = get_settings()
    print(f"env={s.env}  llm={s.llm_provider}/{s.llm_model}  "
          f"judge={s.judge_provider or s.llm_provider}/{s.judge_model or s.llm_model}  "
          f"embeddings={s.embedding_provider}/{s.embedding_model}")

    problems: list[str] = []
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
    vector = get_embeddings().embed_query("login test case for an e-commerce site")
    print(f"embedding: {len(vector)} dimensions")
    print("\nAll checks passed.")
    return 0


def main() -> int:
    configure_logging()
    parser = argparse.ArgumentParser(prog="qa-platform")
    parser.add_argument("command", choices=["doctor"])
    args = parser.parse_args()
    try:
        if args.command == "doctor":
            return doctor()
    except QAPlatformError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())