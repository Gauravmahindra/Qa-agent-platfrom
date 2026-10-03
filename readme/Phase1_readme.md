# Agentic QA Platform: Production-Grade Restart

You're right that the last setup was a tutorial layout, not a platform[cite: 2]. Everything restarts here, and the repo is generic[cite: 2]. Nothing is tied to a vendor, and every paid option plugs in later without touching business code[cite: 2].

---

## 1. Reality check before we build

Three claims in your brief need precise answers, because interviewers probe exactly these[cite: 2].

### "It should learn by itself from my inputs."
In production this does not mean retraining model weights[cite: 2]. That needs thousands of clean examples, GPUs, and it can silently break the model[cite: 2]. What teams actually build is a feedback loop[cite: 2]:

1. Capture every interaction (question, retrieved context, answer, tool calls) with a trace ID[cite: 2].
2. You give feedback (accept, reject, correct)[cite: 2].
3. Only human-approved items are promoted[cite: 2]. Auto-learning from everything lets bad data poison the system[cite: 2].
4. Approved items improve the system in three ways, none of which touch model weights[cite: 2]:
   - approved test cases and corrections go into the knowledge index, so retrieval gets better[cite: 2];
   - approved examples go into a few-shot example store, retrieved per task type[cite: 2];
   - rejected outputs become regression cases in the evaluation dataset, so the same mistake is caught forever[cite: 2].
5. Prompt or retrieval changes are promoted only if the evaluation score is at least the baseline (an eval-gated release)[cite: 2].

It gets better over time, measurably, and it can't get silently worse[cite: 2]. Fine-tuning becomes an optional later phase once you have enough approved data[cite: 2].

### "The agent should change my automation repo."
The agent never edits your main branch[cite: 2]. It works in an isolated git worktree and branch, restricts writes to allowed paths, runs lint and the target tests, shows you the diff, pauses for your approval, and only then commits a branch or opens a PR[cite: 2].

### "Production-ready with free models."
The architecture can be production-grade today[cite: 2]. A local 8B model, though, is weak at tool calling and weak as an evaluation judge[cite: 2]. So we lean on deterministic checks first (no LLM needed), use LLM judges second, and let you swap in a stronger model with one config change[cite: 2].

---

## 2. Architecture

Your diagram is a straight line[cite: 2]. Real systems have two extra things: evaluation runs in two places, and results loop back into the knowledge base[cite: 2].

```
                  ┌────────────────────────────────────────────────┐
                  │  Interfaces:  REST API  ·  CLI  ·  MCP clients │
                  └──────────────────────┬─────────────────────────┘
                                         ▼
                  ┌────────────────────────────────────────────────┐
                  │  Agent (LangGraph): plan → act → verify         │
                  │  state · checkpoints · human approval · retries │
                  └───────┬───────────────────────────┬────────────┘
                          ▼                           ▼
              ┌────────────────────┐      ┌─────────────────────────┐
              │ Knowledge (RAG)     │      │ Tools via MCP server     │
              │ ingest→chunk→embed  │      │ run_tests · read_repo ·  │
              │ →vector DB→retrieve │      │ propose_change · results │
              │ →rerank→cite        │      └───────────┬─────────────┘
              └─────────┬──────────┘                  ▼
                        │                   ┌─────────────────────────┐
                        │                   │ Execution layer          │
                        │                   │ sandboxed git worktree   │
                        │                   │ → pytest/Playwright/API  │
                        │                   │ → your automation repo   │
                        │                   └───────────┬─────────────┘
                        ▼                               ▼
              ┌──────────────────────────────────────────────────────┐
              │ Gateway: LLM + embeddings behind one interface        │
              │ (Ollama · OpenAI-compatible servers · paid providers) │
              └──────────────────────────────────────────────────────┘
```

**Cross-cutting:** config · structured logging · tracing · storage (DB)[cite: 2] 
**Online eval:** guardrails on each request (grounded? valid JSON? tool allowed?)[cite: 2] 
**Offline eval:** datasets + metrics in CI, with quality gates[cite: 2] 
**Learning loop:** feedback → human approval → knowledge/few-shot/eval set → gated release[cite: 2] 

**Pattern:** ports and adapters (hexagonal)[cite: 2]. Business logic depends on small interfaces, and vendors sit in adapters[cite: 2]. In Java terms it is the same as coding to an interface with a Spring profile per environment[cite: 2]. It is the reason "free now, paid later" costs one config line[cite: 2].

---

## 3. Technology decisions: why this, why not the others

| Concern | Choice | Why | Why not the alternatives | Switch when |
| :--- | :--- | :--- | :--- | :--- |
| **Agent orchestration** | LangGraph[cite: 2] | Explicit state machine, checkpointing (resume after crash), built-in human-in-the-loop interrupts, tool calling[cite: 2] | **CrewAI/AutoGen**: faster demos, but the control flow is implicit, and debugging and testing are harder.<br>**Plain Python loop**: fine for toy agents, but you rebuild persistence and approvals yourself.[cite: 2] | Never needed. It is the interview standard.[cite: 2] |
| **LLM abstraction** | LangChain chat-model interface behind our own registry[cite: 2] | LangGraph speaks it, so tool binding works everywhere[cite: 2] | **LiteLLM**: great gateway (100+ providers, budgets) but another moving part now.[cite: 2] | You need cost tracking or fallbacks across providers: put LiteLLM behind the registry.[cite: 2] |
| **Local LLM** | Ollama[cite: 2] | One-command install, runs on a laptop, OpenAI-compatible API[cite: 2] | **vLLM**: much higher throughput, needs a GPU server.<br>**llama.cpp**: lower-level.[cite: 2] | Serving many users: vLLM, through our openai_compatible adapter.[cite: 2] |
| **Vector DB** | Qdrant[cite: 2] | Purpose-built, open source, metadata filtering, hybrid (dense plus keyword) search, runs embedded for dev and as a server for prod[cite: 2] | **Chroma**: easiest, but weaker for production filtering and ops.<br>**pgvector**: excellent if you already run Postgres, but less feature-rich retrieval.<br>**Pinecone**: paid SaaS.[cite: 2] | Already standardised on Postgres: pgvector.<br>Want zero ops: managed Qdrant or Pinecone.[cite: 2] |
| **Relational store** | SQLAlchemy (SQLite in dev, Postgres in prod)[cite: 2] | Feedback, run history and eval results are relational data[cite: 2] | **Files or JSON**: break under concurrency and can't be queried.[cite: 2] | Always Postgres in production.[cite: 2] |
| **API** | FastAPI[cite: 2] | Typed schemas (Pydantic), async, auto docs[cite: 2] | **Flask**: no built-in validation.<br>**Django**: too heavy.[cite: 2] | Never needed.[cite: 2] |
| **Tool protocol** | MCP (official SDK)[cite: 2] | Tools become reusable by any agent or IDE, not just ours[cite: 2] | **Hard-coded LangChain tools**: work, but are locked to one app.[cite: 2] | We use both: tools are defined once and exposed via MCP.[cite: 2] |
| **Evaluation** | Deterministic metrics + DeepEval + RAGAS[cite: 2] | Deterministic checks are cheap and reliable. DeepEval gives pytest-native LLM metrics. RAGAS has the standard RAG metrics.[cite: 2] | **One tool only**: each has gaps.<br>**Only LLM judges**: unreliable with weak judge models.[cite: 2] | Add a stronger judge when scores look noisy.[cite: 2] |
| **Observability** | OpenTelemetry-style tracing, Langfuse (self-hosted) later[cite: 2] | Open source, shows every LLM and tool call[cite: 2] | **LangSmith**: excellent but a paid SaaS.[cite: 2] | A team already pays for it.[cite: 2] |
| **Config** | pydantic-settings[cite: 2] | Typed, validated, env-driven, secrets masked[cite: 2] | **Raw os.getenv**: no validation, typos fail late.[cite: 2] | Never.[cite: 2] |
| **Packaging** | pyproject.toml + editable install[cite: 2] | Standard, no sys.path hacks[cite: 2] | **requirements.txt only**: no package metadata.[cite: 2] | Never.[cite: 2] |
| **Quality tooling** | ruff + mypy + pytest[cite: 2] | One fast linter and formatter, real type checks[cite: 2] | **flake8+black+isort**: three tools doing one tool's job.[cite: 2] | Never.[cite: 2] |

---

## 4. Repo structure

```
qa-agent-platform/
├── pyproject.toml            # deps, tool config
├── Makefile                  # make install | lint | test | doctor
├── .env.example  .gitignore  README.md
├── docker-compose.yml        # Qdrant (added in the RAG step)
├── configs/                  # prompts, policies, eval thresholds (versioned)
├── src/qa_platform/
│   ├── core/                 # settings, logging, errors  (no vendor code)
│   ├── gateway/              # LLM + embeddings registry   (adapters)
│   ├── storage/              # DB models, feedback, runs
│   ├── knowledge/            # ingest, chunk, index, retrieve, rerank
│   ├── execution/            # workspace (git worktree), runners, result parsers
│   ├── tools/                # tool definitions with allowlists
│   ├── mcp_server/           # exposes tools over MCP
│   ├── agent/                # LangGraph graphs, skills, approval flow
│   ├── learning/             # feedback, memory, prompt registry, promotion gate
│   ├── evaluation/           # datasets, metrics, runners, reports
│   ├── api/                  # FastAPI app
│   └── cli.py
├── datasets/                 # eval datasets (JSONL), versioned in git
├── tests/{unit,integration,eval}/
└── .github/workflows/
```

**Why `src/` layout:** tests can only import the installed package, so you never accidentally test files that won't ship[cite: 2].

The target automation repo (your Playwright and API framework) is not inside this project[cite: 2]. It is configured by path or URL (`QAP_TARGET_REPO`), so the platform works with any automation repo[cite: 2].

---

## 5. Roadmap (eval-driven: every phase ships with its own evals)

| Phase | Build | Interview value |
| :--- | :--- | :--- |
| **1** | Foundation: config, logging, model gateway, doctor command (today)[cite: 2] | Ports and adapters, provider switching[cite: 2] |
| **2** | Storage and tracing[cite: 2] | Why every LLM call must be traceable[cite: 2] |
| **3** | Knowledge: ingest, chunking, hybrid retrieval, rerank, citations, RAG API[cite: 2] | RAG internals and trade-offs[cite: 2] |
| **4** | Execution layer: git worktree sandbox, pytest/Playwright/API runners, result parsing[cite: 2] | Safe tool execution[cite: 2] |
| **5** | Tools and MCP server[cite: 2] | MCP architecture[cite: 2] |
| **6** | Agent: planner/executor graph, tool calling, state, checkpoints, retries, human approval[cite: 2] | Agent vs workflow, HITL[cite: 2] |
| **7** | Skills: generate tests, add cases to repo as a PR, refactor, run and report[cite: 2] | Real-world use cases[cite: 2] |
| **8** | Evaluation: datasets, deterministic metrics, DeepEval/RAGAS, trajectory eval[cite: 2] | Your strongest topic[cite: 2] |
| **9** | Learning loop: feedback, memory, prompt registry, gated promotion[cite: 2] | "How does it improve?"[cite: 2] |
| **10** | Reports, CI/CD quality gates, Docker, README and interview sheet[cite: 2] | Production story[cite: 2] |

---

## Phase 1: Foundation

**Goal:** a typed config, structured logging, and a model gateway where adding a provider is one function[cite: 2]. We also add a doctor command that tells you exactly what is misconfigured[cite: 2].

### 1.1 Create the project

Use Python 3.12[cite: 2]. Many AI libraries lag behind brand-new Python versions (your other project on 3.14 can stay as is)[cite: 2].

```bash
brew install python@3.12
mkdir qa-agent-platform && cd qa-agent-platform
python3.12 -m venv .venv && source .venv/bin/activate
python --version                       # 3.12.x

mkdir -p src/qa_platform/{core,gateway,storage,knowledge,execution,tools,mcp_server,agent,learning,evaluation,api} \
         configs datasets tests/{unit,integration,eval} .github/workflows
for d in src/qa_platform src/qa_platform/*/; do touch "$d/__init__.py"; done
```

Install Ollama and two models (free, local)[cite: 2]:

```bash
brew install ollama
ollama serve                           # skip if the desktop app is running
ollama pull llama3.1:8b                # chat; use llama3.2:3b if you have 8 GB RAM
ollama pull nomic-embed-text           # embeddings
```

### 1.2 pyproject.toml

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "qa-agent-platform"
version = "0.1.0"
description = "Agentic QA platform: RAG, agents, MCP tools, evaluation"
requires-python = ">=3.11,<3.14"
dependencies = [
  "pydantic>=2.7",
  "pydantic-settings>=2.4",
  "structlog>=24.1",
  "httpx>=0.27",
  "langchain-core>=0.3",
  "langchain-ollama>=0.3",
]

[project.optional-dependencies]
openai-compatible = ["langchain-openai>=0.2"]   # vLLM, LM Studio, llama.cpp server, or OpenAI itself
dev = ["pytest>=8", "pytest-cov>=5", "ruff>=0.6", "mypy>=1.11"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra --strict-markers"
markers = [
  "unit: fast, no network or LLM",
  "integration: needs Ollama / services running",
  "eval: model-quality evaluation",
]

[tool.ruff]
line-length = 100
src = ["src", "tests"]
[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "SIM"]

[tool.mypy]
python_version = "3.12"
strict = true
ignore_missing_imports = true
```

```bash
pip install -e ".[dev]"
```

`-e` (editable) installs the project in development mode, so import `qa_platform` works everywhere and edits apply instantly[cite: 2].

### 1.3 .gitignore and .env.example

```gitignore
.venv/
__pycache__/
*.pyc
.pytest_cache/
.mypy_cache/
.ruff_cache/
.env
.data/
reports/
*.log
.idea/
.vscode/
```

```bash
# .env.example  (copy to .env; never commit .env)
QAP_ENV=dev                              # dev | ci | prod
QAP_LOG_LEVEL=INFO

# Chat model used by the application
QAP_LLM_PROVIDER=ollama                  # ollama | openai_compatible | (anything you register)
QAP_LLM_MODEL=llama3.1:8b
QAP_LLM_TEMPERATURE=0
QAP_LLM_TIMEOUT_S=120

# Judge model used ONLY by evaluation (empty = same as the app model)
QAP_JUDGE_PROVIDER=
QAP_JUDGE_MODEL=

# Embeddings (separate on purpose)
QAP_EMBEDDING_PROVIDER=ollama
QAP_EMBEDDING_MODEL=nomic-embed-text

QAP_OLLAMA_BASE_URL=http://localhost:11434

# For provider=openai_compatible (vLLM, LM Studio, or a paid API)
QAP_OPENAI_COMPATIBLE_BASE_URL=
QAP_OPENAI_COMPATIBLE_API_KEY=

# Used from later phases
QAP_QDRANT_URL=http://localhost:6333
QAP_DATABASE_URL=sqlite:///.data/qap.db
QAP_TARGET_REPO=                         # path to your automation repo
```

```bash
cp .env.example .env
```

### 1.4 src/qa_platform/core/settings.py

```python
"""Typed, validated configuration. Every variable is prefixed QAP_."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="QAP_", env_file=".env", extra="ignore"
    )

    env: Literal["dev", "ci", "prod"] = "dev"
    log_level: str = "INFO"

    llm_provider: str = "ollama"
    llm_model: str = "llama3.1:8b"
    llm_temperature: float = 0.0
    llm_timeout_s: float = 120.0

    judge_provider: str = ""
    judge_model: str = ""

    embedding_provider: str = "ollama"
    embedding_model: str = "nomic-embed-text"

    ollama_base_url: str = "http://localhost:11434"
    openai_compatible_base_url: str = ""
    openai_compatible_api_key: SecretStr = SecretStr("not-needed")

    qdrant_url: str = "http://localhost:6333"
    database_url: str = "sqlite:///.data/qap.db"
    target_repo: Path | None = None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
```

**Why this and not os.getenv:** `QAP_LLM_TEMPERATURE=abc` fails at startup with a clear message instead of crashing inside a model call[cite: 2]. `SecretStr` prints as `**********`, so keys can't leak into logs[cite: 2]. `Literal["dev","ci","prod"]` rejects typos[cite: 2].

### 1.5 src/qa_platform/core/errors.py

```python
"""Project exceptions. Catch these at API/CLI boundaries and show a clean message."""


class QAPlatformError(Exception):
    """Base class for all expected platform errors."""


class ConfigurationError(QAPlatformError):
    """Missing or invalid configuration."""
```

### 1.6 src/qa_platform/core/logging.py

```python
"""Structured logging: readable in dev, JSON in CI/prod (searchable and parsable)."""
from __future__ import annotations

import logging

import structlog

from qa_platform.core.settings import get_settings


def configure_logging() -> None:
    s = get_settings()
    level = getattr(logging, s.log_level.upper(), logging.INFO)
    renderer = (
        structlog.dev.ConsoleRenderer()
        if s.env == "dev"
        else structlog.processors.JSONRenderer()
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,   # run_id / trace_id attach here later
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
    )


def get_logger(name: str):
    return structlog.get_logger(name)
```

**Why structured logs:** `log.info("llm_call", model="x", ms=840)` produces key-value data[cite: 2]. When thousands of agent steps run, you filter by `run_id` or `tool=run_tests` instead of grepping prose[cite: 2]. Plain logging strings can't do that[cite: 2].

### 1.7 src/qa_platform/gateway/llm.py: the heart of Phase 1

```python
"""Model gateway: the ONLY place that knows about LLM vendors.

Application code calls get_chat_model() / get_embeddings(). To support a new
provider, write one builder function and decorate it. Nothing else changes.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from qa_platform.core.errors import ConfigurationError
from qa_platform.core.settings import get_settings

Role = Literal["app", "judge"]


@dataclass(frozen=True)
class ChatSpec:
    provider: str
    model: str
    temperature: float
    timeout_s: float


@dataclass(frozen=True)
class EmbeddingSpec:
    provider: str
    model: str


ChatBuilder = Callable[[ChatSpec], BaseChatModel]
EmbeddingBuilder = Callable[[EmbeddingSpec], Embeddings]

_CHAT: dict[str, ChatBuilder] = {}
_EMBED: dict[str, EmbeddingBuilder] = {}


def register_chat(name: str) -> Callable[[ChatBuilder], ChatBuilder]:
    def decorator(fn: ChatBuilder) -> ChatBuilder:
        _CHAT[name.lower()] = fn
        return fn
    return decorator


def register_embeddings(name: str) -> Callable[[EmbeddingBuilder], EmbeddingBuilder]:
    def decorator(fn: EmbeddingBuilder) -> EmbeddingBuilder:
        _EMBED[name.lower()] = fn
        return fn
    return decorator


# ---------------------------------------------------------------- adapters
@register_chat("ollama")
def _ollama_chat(spec: ChatSpec) -> BaseChatModel:
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=spec.model,
        base_url=get_settings().ollama_base_url,
        temperature=spec.temperature,
        client_kwargs={"timeout": spec.timeout_s},
    )


@register_chat("openai_compatible")
def _openai_compatible_chat(spec: ChatSpec) -> BaseChatModel:
    """Any server speaking the OpenAI API: vLLM, LM Studio, llama.cpp, or OpenAI itself."""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        raise ConfigurationError(
            "Install the extra first: pip install -e '.[openai-compatible]'"
        ) from None
    s = get_settings()
    if not s.openai_compatible_base_url:
        raise ConfigurationError("QAP_OPENAI_COMPATIBLE_BASE_URL is not set.")
    return ChatOpenAI(
        model=spec.model,
        base_url=s.openai_compatible_base_url,
        api_key=s.openai_compatible_api_key,
        temperature=spec.temperature,
        timeout=spec.timeout_s,
    )


@register_embeddings("ollama")
def _ollama_embeddings(spec: EmbeddingSpec) -> Embeddings:
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(model=spec.model, base_url=get_settings().ollama_base_url)


# ------------------------------------------------------------------ public API
def _chat_spec(role: Role) -> ChatSpec:
    s = get_settings()
    if role == "judge":   # judge falls back to the app model; always temperature 0
        return ChatSpec(
            provider=s.judge_provider or s.llm_provider,
            model=s.judge_model or s.llm_model,
            temperature=0.0,
            timeout_s=s.llm_timeout_s,
        )
    return ChatSpec(s.llm_provider, s.llm_model, s.llm_temperature, s.llm_timeout_s)


def get_chat_model(role: Role = "app") -> BaseChatModel:
    spec = _chat_spec(role)
    builder = _CHAT.get(spec.provider.lower())
    if builder is None:
        raise ConfigurationError(
            f"Unknown LLM provider '{spec.provider}'. Registered: {sorted(_CHAT)}."
        )
    return builder(spec)


def get_embeddings() -> Embeddings:
    s = get_settings()
    spec = EmbeddingSpec(s.embedding_provider, s.embedding_model)
    builder = _EMBED.get(spec.provider.lower())
    if builder is None:
        raise ConfigurationError(
            f"Unknown embedding provider '{spec.provider}'. Registered: {sorted(_EMBED)}."
        )
    return builder(spec)
```

**Design decisions explained:**
- **Registry plus decorator** (instead of an `if/elif` chain)[cite: 2]. Adding Anthropic later is a 6-line function with `@register_chat("anthropic")`[cite: 2]. No existing code is edited[cite: 2]. That is the open/closed principle[cite: 2].
- **Lazy imports inside builders.** You only need the packages for the providers you use, and a missing optional package gives a clear message[cite: 2].
- **Two roles, app and judge.** In evaluation, the model grading answers should be independent of, and ideally stronger than, the model being graded[cite: 2]. A weak judge produces noisy scores[cite: 2]. Separate config lets you run a free local app model with a stronger judge only in CI[cite: 2].
- **Chat and embeddings separate.** If you change the embedding model, every stored vector becomes invalid and you must re-index[cite: 2]. Changing the chat model costs nothing[cite: 2]. Some vendors (Anthropic, for example) don't offer embeddings at all[cite: 2].
- **openai_compatible adapter.** vLLM, LM Studio, llama.cpp and Ollama's own OpenAI endpoint all speak this protocol[cite: 2]. It is your free path to production-scale open-source serving, and the same adapter also reaches paid OpenAI-style APIs[cite: 2].

### 1.8 src/qa_platform/cli.py: the doctor command

```python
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
```

### 1.9 Tests: tests/unit/test_gateway.py

```python
import pytest

from qa_platform.core.errors import ConfigurationError
from qa_platform.core.settings import get_settings
from qa_platform.gateway import llm

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _fresh_settings():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_defaults_are_local_and_free():
    s = get_settings()
    assert s.llm_provider == "ollama"
    assert s.llm_temperature == 0


def test_unknown_provider_lists_registered_ones(monkeypatch):
    monkeypatch.setenv("QAP_LLM_PROVIDER", "nope")
    with pytest.raises(ConfigurationError, match="Registered: .*ollama"):
        llm.get_chat_model()


def test_judge_falls_back_to_app_model(monkeypatch):
    monkeypatch.setenv("QAP_LLM_MODEL", "app-model")
    assert llm._chat_spec("judge").model == "app-model"


def test_judge_can_be_a_different_model_and_is_deterministic(monkeypatch):
    monkeypatch.setenv("QAP_LLM_TEMPERATURE", "0.7")
    monkeypatch.setenv("QAP_JUDGE_MODEL", "strong-judge")
    spec = llm._chat_spec("judge")
    assert spec.model == "strong-judge"
    assert spec.temperature == 0.0


def test_new_provider_needs_only_one_registered_function(monkeypatch):
    seen = {}

    def fake_builder(spec):
        seen["spec"] = spec
        return "fake-model"

    monkeypatch.setitem(llm._CHAT, "fake", fake_builder)
    monkeypatch.setenv("QAP_LLM_PROVIDER", "fake")
    monkeypatch.setenv("QAP_LLM_MODEL", "x1")

    assert llm.get_chat_model() == "fake-model"
    assert seen["spec"].model == "x1"


def test_invalid_temperature_fails_fast(monkeypatch):
    monkeypatch.setenv("QAP_LLM_TEMPERATURE", "abc")
    with pytest.raises(Exception, match="temperature"):
        get_settings()
```

### 1.10 Makefile (recipe lines must start with a TAB)

```makefile
.PHONY: install lint typecheck test doctor

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests && ruff format --check src tests

typecheck:
	mypy src

test:
	pytest -m unit

doctor:
	python -m qa_platform.cli doctor
```

### 1.11 Verify

```bash
pytest -m unit                          # 6 passed, no Ollama needed
ruff check src tests                    # clean
python -m qa_platform.cli doctor        # needs Ollama running
```

**Expected doctor output:**

```
env=dev  llm=ollama/llama3.1:8b  judge=ollama/llama3.1:8b  embeddings=ollama/nomic-embed-text
chat     : 'OK' (2.3s)
embedding: 768 dimensions

All checks passed.
```

Test the failure messages too[cite: 2]. Stop Ollama, run `doctor`, and you should be told exactly what to run[cite: 2]. Then set `QAP_LLM_PROVIDER=nope` and read the error[cite: 2].

**Checkpoint commit:**

```bash
git init && git branch -M main
git add . && git commit -m "Phase 1: settings, logging, model gateway, doctor"
```

---

### 1.12 Interview notes for Phase 1

- **"How do you avoid vendor lock-in?"**  
  The gateway: business code depends on LangChain's `BaseChatModel` interface, and vendors are registered adapters selected by config[cite: 2]. Adding a provider means writing one function and editing no other file[cite: 2].
- **"Why a separate judge model?"**  
  Self-grading is biased, and weak judges give noisy scores[cite: 2]. Keep a cheap model for the app and a stronger one for evaluation only[cite: 2].
- **"Why temperature 0?"**  
  QA outputs (tool choice, test code, grading) need repeatability[cite: 2]. It is close to deterministic, not perfectly so, which is why evaluation uses repeated runs and thresholds, not single results[cite: 2].
- **"Local vs hosted models?"**  
  Local gives privacy, zero cost and offline CI, but small models are weak at tool calling and judging[cite: 2]. Hosted gives quality and SLAs but costs money and sends data out[cite: 2]. We design for both and measure the difference with evals[cite: 2].
- **"Why typed settings?"**  
  Misconfiguration should fail at startup with a clear message, not at 2 AM inside a model call[cite: 2].

---

### Your tasks now

1. Run the commands in 1.1 to 1.11[cite: 2].
2. Run `make doctor` and `pytest -m unit`, and paste any failure[cite: 2].
3. **Optional experiment:** install `pip install -e ".[openai-compatible]"`, point `QAP_OPENAI_COMPATIBLE_BASE_URL` at `http://localhost:11434/v1` (Ollama's OpenAI-style endpoint), set `QAP_LLM_PROVIDER=openai_compatible`, and run `doctor`[cite: 2]. You will have switched providers without touching code[cite: 2].