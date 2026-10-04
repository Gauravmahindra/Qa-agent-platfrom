# Phase 5: Tools and the MCP Server

By the end of this phase, every capability the agent will use is defined once as a typed, validated, traced tool[cite: 6]. That one definition is exposed in two ways: as an MCP server (any MCP client can use it) and as LangChain tools (our agent in Phase 6)[cite: 6].

```
                  Tool registry (defined ONCE) 
 MCP client ──► MCP server ──► name · description · args schema · risk · handler ◄── LangChain ◄── Phase 6 agent
 (any host)                       validate · allowlist · trace · run · redact
                                                    │
     ┌───────────────────┬──────────────────────────┼──────────────────────────┬──────────────────────────┐
     ▼                   ▼                          ▼                          ▼                          ▼
search_knowledge   ask_knowledge                list_tests                 run_tests                get_run_result
 (Phase 3 RAG)     (Phase 3 RAG)            (Phase 4 sandbox)          (Phase 4 sandbox)          (Phase 4 sandbox)
```

---

## 1. Design decisions: why this, why not the others

| Decision | Choice | Why | Why not the alternative |
| :--- | :--- | :--- | :--- |
| **Where tools live** | One registry, two adapters (MCP and LangChain)[cite: 6] | Behaviour, validation and tracing are identical whoever calls[cite: 6]. Fix a bug once[cite: 6]. | **Separate tool code per consumer**: code drifts apart, and evals test a different thing than production serves[cite: 6]. |
| **MCP SDK API** | Low-level Server with our own schemas[cite: 6] | Pydantic models generate the JSON schema directly[cite: 6]. Keeps full control over errors and concurrency[cite: 6]. | **FastMCP decorators**: quick for demos, but forces a second definition of every tool[cite: 6]. |
| **Transport** | `stdio` (local subprocess)[cite: 6] | Standard for local tools, no network surface, no auth to design, host manages lifecycle[cite: 6]. | **Streamable HTTP**: right for a shared/remote server, but needs auth, TLS, and multi-user isolation[cite: 6]. |
| **Argument models** | Pydantic with `extra="forbid"`[cite: 6] | Hallucinated arguments are rejected with a precise message the model can correct[cite: 6]. | **Loose dicts**: typos like `suit="smoke"` run the wrong thing silently[cite: 6]. |
| **Blank values** | Treat `""` and `null` as "not provided"[cite: 6] | Small local models send `"env": ""`[cite: 6]. Being liberal in what you accept raises tool success rates[cite: 6]. | **Strict rejection**: more failed calls for no safety benefit[cite: 6]. |
| **Errors** | Returned as data, with `code`, `retryable`, and `hint`[cite: 6] | Model can read an error and react[cite: 6]. | **Raw stack traces**: confuses or crashes the agent loop[cite: 6]. |
| **Failed tests vs failed tools** | A failing test run is a successful tool call (`ok=true`, `status="failed"`)[cite: 6] | The tool did its job[cite: 6]. A broken tool is different from a broken product[cite: 6]. | **Mixing them**: causes the agent to "retry" a test failure as if it were a tool glitch[cite: 6]. |
| **Risk levels** | `read` / `execute` / `write` (write needs approval)[cite: 6] | Human-in-the-loop (Phase 7) hooks in here; MCP annotations (`readOnlyHint`) derive from it[cite: 6]. | **Per-tool ad-hoc checks**: get forgotten easily[cite: 6]. |
| **Output size** | Hard cap, redaction, and small summaries[cite: 6] | Output costs tokens and fills context window[cite: 6]. Prevents small models from losing context[cite: 6]. | **Dumping raw stdout**: wastes prompt space and confuses LLM[cite: 6]. |
| **Tool count** | Five outcome-oriented tools[cite: 6] | More tools mean worse selection, especially for 8B models[cite: 6]. | **One tool per internal function**: API mirror, bad tool design[cite: 6]. |

---

## 2. Setup

```bash
source .venv/bin/activate
mkdir -p src/qa_platform/tools src/qa_platform/mcp_server scripts
touch src/qa_platform/tools/__init__.py src/qa_platform/mcp_server/__init__.py
```

### Dependency updates (`pyproject.toml`)

```toml
dependencies = [
  "mcp>=1.10",
]

[project.scripts]
qa-platform = "qa_platform.cli:main"
qa-platform-mcp = "qa_platform.mcp_server.server:main"
```

```bash
pip install -e ".[dev]"
```

### Settings & Environment Variables

Add inside `Settings` in `src/qa_platform/core/settings.py`:

```python
    mcp_tools: str = ""                  # comma-separated allowlist; empty = all tools
    mcp_read_only: bool = False          # expose only read-risk tools
    mcp_max_concurrent_runs: int = 2     # cap on simultaneous execute-risk calls
    tool_output_max_chars: int = 8000
```

Add to `.env`:

```bash
QAP_MCP_TOOLS=                           # e.g. search_knowledge,list_tests (empty = all)
QAP_MCP_READ_ONLY=false
QAP_MCP_MAX_CONCURRENT_RUNS=2
QAP_TOOL_OUTPUT_MAX_CHARS=8000
```

---

## 3. Core Prerequisites & Fixes

### Fix A: Redirect Structured Logging to STDERR (`src/qa_platform/core/logging.py`)

```python
"""Structured logging: readable in dev, JSON in CI/prod.

Always writes to STDERR: stdout is the protocol channel of the MCP stdio server.
"""
from __future__ import annotations

import logging
import sys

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
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
    )


def get_logger(name: str):
    return structlog.get_logger(name)
```

### Fix B: Specific Exception for Invalid Run Requests

In `src/qa_platform/core/errors.py`:

```python
class InvalidRunRequestError(ExecutionError):
    """The run request violated an allowlist. The caller can fix it and retry."""
```

In `src/qa_platform/execution/spec.py`:

```python
from qa_platform.core.errors import ExecutionError, InvalidRunRequestError

# In validate_spec():
raise InvalidRunRequestError("Invalid run request: " + "; ".join(problems))
```

### New Capability: List Tests (`src/qa_platform/execution/spec.py` & `service.py`)

In `src/qa_platform/execution/spec.py`:

```python
def build_collect_command(spec: RunSpec, python: Path) -> list[str]:
    cmd = [str(python), "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
           "--color=no"]
    if spec.suite != "all":
        cmd += ["-m", spec.suite]
    if spec.env:
        cmd += ["--env", spec.env]
    if spec.keyword:
        cmd += ["-k", spec.keyword]
    return cmd + TARGET_PATHS[spec.target]
```

In `src/qa_platform/execution/service.py`:

```python
import tempfile
from qa_platform.execution.results import error_excerpt

_NODEID_LINE = re.compile(r"^tests/[^\s]*\.py::.+$")

# Inside ExecutionService:
    def list_tests(self, spec: RunSpec) -> list[str]:
        """Collects test ids in a clean checkout, without running anything."""
        validate_spec(spec, self._available_envs(), self.max_workers)
        command = build_collect_command(spec, self.python)
        env = build_env(self.repo, self.python, self.passthrough)
        with tempfile.TemporaryDirectory() as tmp:
            out, err = Path(tmp) / "out.log", Path(tmp) / "err.log"
            with self.workspaces.temporary(spec.ref or self.default_ref) as ws:
                code, timed_out = run_process(command, ws.path, env, 120, out, err)
            text = out.read_text(encoding="utf-8", errors="replace")
            stderr = tail(err, 800)
        if timed_out:
            raise ExecutionError("Collecting tests timed out after 120s")
        if code not in (0, 5):
            raise ExecutionError(f"Collecting tests failed: {error_excerpt(text) or stderr}")
        ids = [ln.strip() for ln in text.splitlines() if _NODEID_LINE.match(ln.strip())]
        return list(dict.fromkeys(ids))
```

---

## 4. Implementation Code

### `src/qa_platform/tools/base.py`

```python
"""Tool contracts: how a capability is described, called, and how it fails."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator


class Risk(StrEnum):
    READ = "read"          # no side effects
    EXECUTE = "execute"    # runs code or tests: bounded side effects, no persistent edits
    WRITE = "write"        # changes the automation repo: needs human approval (Phase 7)


class ToolArgs(BaseModel):
    """Base for every tool's arguments."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    @model_validator(mode="before")
    @classmethod
    def _blank_means_missing(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if v is not None and v != ""}
        return data


class ToolFailure(Exception):
    """Raised by handlers for expected problems the model should hear about."""

    def __init__(
        self, code: str, message: str, retryable: bool = False, hint: str | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.hint = hint


@dataclass
class ToolError:
    code: str
    message: str
    retryable: bool = False
    hint: str | None = None


@dataclass
class ToolResult:
    ok: bool
    data: Any = None
    error: ToolError | None = None

    @classmethod
    def success(cls, data: Any) -> ToolResult:
        return cls(ok=True, data=data)

    @classmethod
    def fail(cls, error: ToolError) -> ToolResult:
        return cls(ok=False, error=error)

    def to_dict(self) -> dict[str, Any]:
        if self.ok:
            return {"ok": True, "data": self.data}
        assert self.error is not None
        err = {"code": self.error.code, "message": self.error.message,
               "retryable": self.error.retryable}
        if self.error.hint:
            err["hint"] = self.error.hint
        return {"ok": False, "error": err}

    def to_json(self, max_chars: int = 8000) -> str:
        """Always valid JSON, even when the payload is too large to send whole."""
        text = json.dumps(self.to_dict(), ensure_ascii=False, default=str)
        if len(text) <= max_chars:
            return text
        return json.dumps(
            {
                "ok": self.ok,
                "truncated": True,
                "preview": text[: max(100, max_chars - 200)],
                "hint": "Output was too large. Narrow the request (filters, node ids).",
            },
            ensure_ascii=False,
        )


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[ToolArgs]
    handler: Callable[[Any], Any]
    risk: Risk = Risk.READ

    @property
    def needs_approval(self) -> bool:
        return self.risk is Risk.WRITE

    def input_schema(self) -> dict[str, Any]:
        return self.args_model.model_json_schema()
```

### `src/qa_platform/tools/registry.py`

```python
"""The registry: the single entry point for every tool call, from any consumer."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx
from pydantic import ValidationError

from qa_platform.core.errors import (
    ConfigurationError,
    ExecutionError,
    InvalidRunRequestError,
    QAPlatformError,
)
from qa_platform.core.logging import get_logger
from qa_platform.core.redaction import sanitize
from qa_platform.observability.tracer import current_run_id, span, start_run
from qa_platform.tools.base import ToolError, ToolFailure, ToolResult, ToolSpec

log = get_logger(__name__)
MAX_STRING_CHARS = 2000


def _validation_error(exc: ValidationError) -> ToolError:
    problems = []
    for err in exc.errors(include_url=False, include_input=False, include_context=False):
        field = ".".join(str(p) for p in err["loc"]) or "arguments"
        problems.append(f"{field}: {err['msg']}")
    return ToolError(
        "invalid_arguments", "; ".join(problems), retryable=True,
        hint="Fix the listed arguments and call the tool again.",
    )


def _map_exception(tool: str, exc: Exception) -> ToolError:
    if isinstance(exc, ToolFailure):
        return ToolError(exc.code, exc.message, exc.retryable, exc.hint)
    if isinstance(exc, InvalidRunRequestError):
        return ToolError("invalid_arguments", str(exc), True, "Correct the request and retry.")
    if isinstance(exc, ConfigurationError):
        return ToolError("not_configured", str(exc), False, "An operator must fix the setup.")
    if isinstance(exc, ExecutionError):
        return ToolError("execution_error", str(exc), False)
    if isinstance(exc, QAPlatformError):
        return ToolError("platform_error", str(exc), False)
    if isinstance(exc, ConnectionError | TimeoutError | httpx.TransportError):
        return ToolError("dependency_unavailable", f"{type(exc).__name__}: a dependency "
                         "(model server or database) is unreachable.", True,
                         "Retry once; if it persists, report it.")
    log.error("tool_crashed", tool=tool, error=sanitize(f"{type(exc).__name__}: {exc}", 300))
    return ToolError("internal_error", f"Unexpected {type(exc).__name__} inside the tool.",
                     False, "Do not retry blindly. Report this to the operator.")


@contextmanager
def _traced(spec: ToolSpec, arguments: dict[str, Any]) -> Iterator[Any]:
    if current_run_id() is None:
        with start_run("tool_call", input={"tool": spec.name, "args": arguments},
                       tags=["tool"]) as run:
            yield run
    else:
        with span("tool", spec.name, input=arguments) as sp:
            yield sp


class ToolRegistry:
    def __init__(self, max_output_chars: int = 8000) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self.max_output_chars = max_output_chars

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool '{spec.name}' is already registered")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def names(self, allowed: set[str] | None = None) -> list[str]:
        return [n for n in self._tools if allowed is None or n in allowed]

    def specs(self, allowed: set[str] | None = None) -> list[ToolSpec]:
        return [self._tools[n] for n in self.names(allowed)]

    def call(
        self, name: str, arguments: dict[str, Any] | None, allowed: set[str] | None = None
    ) -> ToolResult:
        spec = self._tools.get(name)
        if spec is None or (allowed is not None and name not in allowed):
            return ToolResult.fail(ToolError(
                "unknown_tool",
                f"Tool '{name}' is not available. Available: {self.names(allowed)}",
                retryable=True,
            ))
        try:
            args = spec.args_model.model_validate(arguments or {})
        except ValidationError as exc:
            return ToolResult.fail(_validation_error(exc))
        try:
            with _traced(spec, arguments or {}) as handle:
                data = sanitize(spec.handler(args), MAX_STRING_CHARS)
                handle.set_output(data)
        except Exception as exc:
            error = _map_exception(spec.name, exc)
            log.warning("tool_error", tool=spec.name, code=error.code)
            return ToolResult.fail(error)
        return ToolResult.success(data)
```

### `src/qa_platform/tools/qa_tools.py`

```python
"""The QA tool catalogue: args schema + handler + risk + prompt descriptions."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

from pydantic import Field

from qa_platform.execution.models import RunSpec
from qa_platform.execution.service import ExecutionService
from qa_platform.knowledge.rag import RagService
from qa_platform.knowledge.retriever import HybridRetriever
from qa_platform.tools.base import Risk, ToolArgs, ToolFailure, ToolSpec
from qa_platform.tools.registry import ToolRegistry

MAX_FAILURES = 20
MAX_LISTED_TESTS = 50
MAX_FILES = 40
PASSAGE_CHARS = 700


@dataclass(frozen=True)
class Services:
    execution: Callable[[], ExecutionService]
    retriever: Callable[[], HybridRetriever]
    rag: Callable[[], RagService]


class SearchKnowledgeArgs(ToolArgs):
    query: str = Field(min_length=2, max_length=500, description=(
        "What to look for: natural language, or an exact ID like TC-LOGIN-004 / REQ-CART-001."))
    top_k: int = Field(5, ge=1, le=10, description="How many passages to return.")
    source_type: str | None = Field(None, pattern=r"^[a-z0-9_-]{1,40}$", description=(
        "Optional filter by document kind: requirements, testcases or framework."))


class AskKnowledgeArgs(ToolArgs):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(5, ge=1, le=10)
    source_type: str | None = Field(None, pattern=r"^[a-z0-9_-]{1,40}$")


class ListTestsArgs(ToolArgs):
    target: Literal["ui", "api", "all"] = Field("all", description="Which test area.")
    suite: Literal["smoke", "regression", "login", "all"] = Field("all", description="Marker.")
    keyword: str | None = Field(None, max_length=120, description="pytest -k expression.")
    ref: str | None = Field(None, max_length=200, description="Git ref. Default: configured.")


class RunTestsArgs(ToolArgs):
    target: Literal["ui", "api", "all"] = Field("ui", description="ui, api or all.")
    suite: Literal["smoke", "regression", "login", "all"] = Field("smoke", description="Marker.")
    env: str | None = Field(None, max_length=31, description="Environment name (dev, qa, etc).")
    browser: Literal["chromium", "firefox", "webkit"] = "chromium"
    shots: Literal["off", "failure", "success", "all"] = Field("failure", description="Screenshots.")
    common_cases: bool = Field(False, description="API only: add generated negative cases.")
    workers: int = Field(1, ge=1, le=8, description="Parallel workers.")
    keyword: str | None = Field(None, max_length=120, description="pytest -k expression.")
    node_ids: list[str] = Field(default_factory=list, max_length=50, description="Exact test IDs.")
    ref: str | None = Field(None, max_length=200, description="Git ref. Default: configured.")


class GetRunResultArgs(ToolArgs):
    run_id: str = Field(pattern=r"^[a-f0-9]{32}$", description="The run_id returned by run_tests.")
    nodeid: str | None = Field(None, max_length=300, description="Test name for failure details.")


def _search(svc: Services, a: SearchKnowledgeArgs) -> dict[str, Any]:
    chunks = svc.retriever().retrieve(a.query, a.top_k, a.source_type)
    if not chunks:
        return {"count": 0, "results": [], "hint": "Nothing matched."}
    return {
        "count": len(chunks),
        "results": [
            {"source": c.source, "section": c.heading, "score": round(c.score, 4),
             "text": c.text[:PASSAGE_CHARS]}
            for c in chunks
        ],
    }


def _ask(svc: Services, a: AskKnowledgeArgs) -> dict[str, Any]:
    r = svc.rag().ask(a.question, a.top_k, a.source_type)
    return {
        "run_id": r.run_id,
        "answer": r.answer,
        "abstained": r.abstained,
        "citations": [{"index": c.index, "source": c.source, "section": c.heading} for c in r.citations],
        "warnings": r.warnings,
    }


def _list_tests(svc: Services, a: ListTestsArgs) -> dict[str, Any]:
    ids = svc.execution().list_tests(RunSpec(target=a.target, suite=a.suite, keyword=a.keyword, ref=a.ref))
    by_file: dict[str, int] = {}
    for node in ids:
        file = node.split("::", 1)[0]
        by_file[file] = by_file.get(file, 0) + 1
    return {
        "total": len(ids),
        "by_file": dict(list(by_file.items())[:MAX_FILES]),
        "tests": ids[:MAX_LISTED_TESTS],
        "truncated": len(ids) > MAX_LISTED_TESTS,
    }


def _summarize(data: dict[str, Any]) -> dict[str, Any]:
    bad = [c for c in data["cases"] if c["status"] in ("failed", "error")]
    return {
        "run_id": data["run_id"],
        "status": data["status"],
        "duration_s": data["duration_s"],
        "commit": data["commit"][:8],
        "total": data["total"],
        "passed": data["passed"],
        "failed": data["failed"],
        "errors": data["errors"],
        "skipped": data["skipped"],
        "failures": [
            {"test": c["nodeid"], "status": c["status"], "message": c["message"][:300]}
            for c in bad[:MAX_FAILURES]
        ],
        "more_failures": max(0, len(bad) - MAX_FAILURES),
        "note": data.get("note"),
    }


def _run_tests(svc: Services, a: RunTestsArgs) -> dict[str, Any]:
    spec = RunSpec(
        target=a.target, suite=a.suite, env=a.env, browser=a.browser, shots=a.shots,
        common_cases=a.common_cases, workers=a.workers, keyword=a.keyword,
        node_ids=tuple(a.node_ids), ref=a.ref,
    )
    return _summarize(svc.execution().run_tests(spec).to_dict())


def _get_run_result(svc: Services, a: GetRunResultArgs) -> dict[str, Any]:
    data = svc.execution().get_result(a.run_id)
    if data is None:
        raise ToolFailure("not_found", f"No test run with id {a.run_id}.", hint="Use run_id from run_tests.")
    if a.nodeid is None:
        return _summarize(data)
    for case in data["cases"]:
        if case["nodeid"] == a.nodeid:
            return {"test": case["nodeid"], "status": case["status"], "duration_s": case["duration_s"],
                    "message": case["message"], "detail": case["detail"]}
    raise ToolFailure("not_found", f"Test {a.nodeid} is not part of run {a.run_id}.")


SEARCH_DESC = (
    "Search the team's QA knowledge base (requirements, test cases, framework conventions).\n"
    "Returns the most relevant passages with source file and section. Use it before answering "
    "questions about expected behaviour and before writing tests."
)
ASK_DESC = (
    "Answer a question from the knowledge base, with citations.\n"
    "Prefer search_knowledge when you want to read the evidence yourself. Use this when you "
    "need a ready-made cited answer."
)
LIST_TESTS_DESC = (
    "List the automated tests that exist for a target and suite, without running them.\n"
    "Use it to find exact test names before run_tests, or to see what a suite covers."
)
RUN_TESTS_DESC = (
    "Run automated tests in an isolated checkout of the committed code and return a summary.\n"
    "Takes seconds to minutes. Check 'status': passed | failed | error | no_tests | timeout."
)
GET_RESULT_DESC = (
    "Get the stored result of an earlier run_tests call.\n"
    "Without 'nodeid' it returns the summary. With 'nodeid' it returns that test's failure text."
)


def build_registry(services: Services, max_output_chars: int = 8000) -> ToolRegistry:
    reg = ToolRegistry(max_output_chars)
    reg.register(ToolSpec("search_knowledge", SEARCH_DESC, SearchKnowledgeArgs, partial(_search, services), Risk.READ))
    reg.register(ToolSpec("ask_knowledge", ASK_DESC, AskKnowledgeArgs, partial(_ask, services), Risk.READ))
    reg.register(ToolSpec("list_tests", LIST_TESTS_DESC, ListTestsArgs, partial(_list_tests, services), Risk.READ))
    reg.register(ToolSpec("run_tests", RUN_TESTS_DESC, RunTestsArgs, partial(_run_tests, services), Risk.EXECUTE))
    reg.register(ToolSpec("get_run_result", GET_RESULT_DESC, GetRunResultArgs, partial(_get_run_result, services), Risk.READ))
    return reg
```

### `src/qa_platform/tools/factory.py`

```python
"""The real, settings-driven registry (built once per process)."""
from __future__ import annotations

from functools import lru_cache

from qa_platform.core.settings import get_settings
from qa_platform.execution.factory import get_execution_service
from qa_platform.knowledge.factory import get_rag_service, get_retriever
from qa_platform.tools.qa_tools import Services, build_registry
from qa_platform.tools.registry import ToolRegistry


@lru_cache(maxsize=1)
def get_registry() -> ToolRegistry:
    services = Services(
        execution=get_execution_service, retriever=get_retriever, rag=get_rag_service
    )
    return build_registry(services, get_settings().tool_output_max_chars)
```

### `src/qa_platform/tools/langchain_adapter.py`

```python
"""Adapter 1: the registry as LangChain tools (used by Phase 6 agent)."""
from __future__ import annotations

from typing import Any

from langchain_core.tools import StructuredTool

from qa_platform.tools.base import ToolSpec
from qa_platform.tools.registry import ToolRegistry


def _wrap(registry: ToolRegistry, spec: ToolSpec, allowed: set[str] | None) -> StructuredTool:
    def run(**kwargs: Any) -> str:
        return registry.call(spec.name, kwargs, allowed).to_json(registry.max_output_chars)

    return StructuredTool(
        name=spec.name, description=spec.description, args_schema=spec.args_model, func=run
    )


def to_langchain_tools(
    registry: ToolRegistry, allowed: set[str] | None = None
) -> list[StructuredTool]:
    return [_wrap(registry, spec, allowed) for spec in registry.specs(allowed)]
```

### `src/qa_platform/mcp_server/server.py`

```python
"""Adapter 2: the registry as an MCP server (stdio transport)."""
from __future__ import annotations

import asyncio
import sys

from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from qa_platform.core.errors import ConfigurationError, QAPlatformError
from qa_platform.core.logging import configure_logging, get_logger
from qa_platform.core.settings import get_settings
from qa_platform.storage.db import init_db
from qa_platform.tools.base import Risk
from qa_platform.tools.factory import get_registry
from qa_platform.tools.registry import ToolRegistry

log = get_logger(__name__)

INSTRUCTIONS = (
    "QA platform tools. Search the knowledge base before answering questions about expected "
    "behaviour. Use list_tests to find test names, run_tests to execute them, and "
    "get_run_result to read failure details."
)


class ToolCallFailed(Exception):
    """Raised so SDK marks MCP result isError=true."""


def resolve_allowed(registry: ToolRegistry, names: list[str], read_only: bool) -> set[str]:
    allowed = set(names) if names else set(registry.names())
    unknown = allowed - set(registry.names())
    if unknown:
        raise ConfigurationError(f"Unknown tool(s) in QAP_MCP_TOOLS: {sorted(unknown)}")
    if read_only:
        allowed = {n for n in allowed if (spec := registry.get(n)) and spec.risk is Risk.READ}
    return allowed


def create_server(
    registry: ToolRegistry, allowed: set[str] | None = None, max_concurrent: int = 2
) -> Server:
    server: Server = Server("qa-platform", instructions=INSTRUCTIONS)
    gate = asyncio.Semaphore(max_concurrent)

    @server.list_tools()
    async def _list_tools() -> list[types.Tool]:
        tools = []
        for spec in registry.specs(allowed):
            read_only = spec.risk is Risk.READ
            tools.append(types.Tool(
                name=spec.name,
                description=spec.description,
                inputSchema=spec.input_schema(),
                annotations=types.ToolAnnotations(
                    readOnlyHint=read_only,
                    destructiveHint=False if read_only else spec.risk is Risk.WRITE,
                    idempotentHint=read_only,
                    openWorldHint=False,
                ),
            ))
        return tools

    @server.call_tool()
    async def _call_tool(name: str, arguments: dict | None) -> list[types.TextContent]:
        spec = registry.get(name)
        gated = spec is not None and spec.risk is not Risk.READ and (
            allowed is None or name in allowed
        )
        if gated:
            async with gate:
                result = await asyncio.to_thread(registry.call, name, arguments or {}, allowed)
        else:
            result = await asyncio.to_thread(registry.call, name, arguments or {}, allowed)
        text = result.to_json(registry.max_output_chars)
        if not result.ok:
            raise ToolCallFailed(text)
        return [types.TextContent(type="text", text=text)]

    return server


async def serve_stdio(registry: ToolRegistry, allowed: set[str], max_concurrent: int) -> None:
    server = create_server(registry, allowed, max_concurrent)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main() -> int:
    configure_logging()
    s = get_settings()
    try:
        init_db()
        registry = get_registry()
        names = [n.strip() for n in s.mcp_tools.split(",") if n.strip()]
        allowed = resolve_allowed(registry, names, s.mcp_read_only)
    except QAPlatformError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    log.info("mcp_server_starting", tools=sorted(allowed), read_only=s.mcp_read_only)
    asyncio.run(serve_stdio(registry, allowed, s.mcp_max_concurrent_runs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

### `src/qa_platform/mcp_server/__main__.py`

```python
from qa_platform.mcp_server.server import main

raise SystemExit(main())
```

### `src/qa_platform/mcp_server/demo_client.py`

```python
"""python -m qa_platform.mcp_server.demo_client"""
from __future__ import annotations

import asyncio
import os
import sys
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def _call(session: ClientSession, name: str, args: dict[str, Any]) -> None:
    result = await session.call_tool(name, args)
    text = result.content[0].text if result.content else ""
    print(f"\n> {name}({args})\n  isError={result.isError}\n  {text[:800]}")


async def run() -> int:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "qa_platform.mcp_server"],
        env=dict(os.environ),
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        listed = await session.list_tools()
        print("Tools offered by the server:")
        for tool in listed.tools:
            summary = (tool.description or "").split("\n")[0]
            print(f"  - {tool.name}: {summary}")
        await _call(session, "search_knowledge", {"query": "TC-LOGIN-004", "top_k": 2})
        await _call(session, "run_tests", {"suite": "nightly"})
        await _call(session, "list_tests", {"target": "ui", "suite": "smoke"})
    return 0


def main() -> int:
    return asyncio.run(run())


if __name__ == "__main__":
    raise SystemExit(main())
```

---

## 5. Launcher Scripts & CLI Updates

### Launcher Script (`scripts/mcp.sh`)

```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python -m qa_platform.mcp_server
```

```bash
chmod +x scripts/mcp.sh
```

### CLI Updates (`src/qa_platform/cli.py`)

Add imports:

```python
from qa_platform.tools.factory import get_registry
```

Add functions:

```python
def cmd_tools() -> int:
    for spec in get_registry().specs():
        summary = spec.description.strip().split("\n")[0]
        print(f"{spec.name:<18} [{spec.risk.value}]  {summary}")
    return 0


def cmd_call_tool(name: str, raw_args: str) -> int:
    try:
        arguments = json.loads(raw_args)
    except ValueError as exc:
        print(f"--args must be valid JSON: {exc}", file=sys.stderr)
        return 2
    result = get_registry().call(name, arguments)
    text = result.to_json(get_settings().tool_output_max_chars)
    print(json.dumps(json.loads(text), indent=2, ensure_ascii=False))
    return 0 if result.ok else 1
```

Add subparsers in `main()`:

```python
    sub.add_parser("tools", help="list tools exposed to agents and MCP clients")
    ct = sub.add_parser("call-tool", help="call one tool directly")
    ct.add_argument("name")
    ct.add_argument("--args", default="{}", help="JSON object with tool arguments")
```

Add dispatch handlers in `main()`:

```python
        if args.command == "tools":
            return cmd_tools()
        if args.command == "call-tool":
            return cmd_call_tool(args.name, args.args)
```

Append `Makefile` targets:

```makefile
.PHONY: tools mcp-demo

tools:
	python -m qa_platform.cli tools

mcp-demo:
	python -m qa_platform.mcp_server.demo_client
```

---

## 6. Unit Tests

### `tests/unit/test_tools_registry.py`

```python
import pytest
from pydantic import Field

from qa_platform.core.errors import ConfigurationError, ExecutionError
from qa_platform.observability.tracer import start_run
from qa_platform.storage import repository as repo
from qa_platform.tools.base import Risk, ToolArgs, ToolFailure, ToolResult, ToolSpec
from qa_platform.tools.registry import ToolRegistry

pytestmark = pytest.mark.unit


class EchoArgs(ToolArgs):
    text: str = Field(min_length=1)
    times: int = Field(1, ge=1, le=3)


def make_registry(handler=None, risk=Risk.READ, max_chars=8000):
    reg = ToolRegistry(max_output_chars=max_chars)
    reg.register(ToolSpec(
        name="echo", description="Echo text back.", args_model=EchoArgs,
        handler=handler or (lambda a: {"echo": a.text * a.times}), risk=risk,
    ))
    return reg


def test_successful_call(db):
    result = make_registry().call("echo", {"text": "hi", "times": 2})
    assert result.ok and result.data == {"echo": "hihi"}


def test_unknown_and_disallowed_tools_look_the_same(db):
    reg = make_registry()
    unknown = reg.call("nope", {})
    hidden = reg.call("echo", {"text": "x"}, allowed=set())
    assert unknown.error.code == hidden.error.code == "unknown_tool"
    assert "Available: []" in hidden.error.message


def test_invalid_arguments_are_explained_and_retryable(db):
    result = make_registry().call("echo", {"times": 9})
    assert result.error.code == "invalid_arguments" and result.error.retryable
    assert "text" in result.error.message and "times" in result.error.message


def test_invented_arguments_are_rejected(db):
    result = make_registry().call("echo", {"text": "a", "shell": "rm -rf /"})
    assert not result.ok and "shell" in result.error.message


def test_blank_values_count_as_missing(db):
    result = make_registry().call("echo", {"text": "a", "times": ""})
    assert result.ok and result.data == {"echo": "a"}


def test_tool_failure_is_passed_through_with_hint(db):
    def handler(_args):
        raise ToolFailure("not_found", "no such thing", hint="try x")

    error = make_registry(handler).call("echo", {"text": "a"}).error
    assert (error.code, error.hint, error.retryable) == ("not_found", "try x", False)


@pytest.mark.parametrize(
    ("exc", "code", "retryable"),
    [
        (ConfigurationError("bad"), "not_configured", False),
        (ExecutionError("nope"), "execution_error", False),
        (ConnectionError("down"), "dependency_unavailable", True),
        (TimeoutError("slow"), "dependency_unavailable", True),
    ],
)
def test_known_errors_are_mapped(db, exc, code, retryable):
    def handler(_args):
        raise exc

    error = make_registry(handler).call("echo", {"text": "a"}).error
    assert (error.code, error.retryable) == (code, retryable)


def test_unexpected_errors_do_not_leak_details(db):
    def handler(_args):
        raise RuntimeError("password=hunter2 at /Users/me/secret")

    error = make_registry(handler).call("echo", {"text": "a"}).error
    assert error.code == "internal_error"
    assert "hunter2" not in error.message and "RuntimeError" in error.message


def test_output_is_redacted_on_the_way_out(db):
    reg = make_registry(lambda a: {"token": "abc123", "ok": 1})
    assert reg.call("echo", {"text": "a"}).data == {"token": "***", "ok": 1}


def test_oversized_output_becomes_valid_truncated_json():
    import json

    result = ToolResult.success({"blob": "x" * 1900})
    data = json.loads(result.to_json(max_chars=300))
    assert data["truncated"] is True and "preview" in data


def test_write_tools_need_approval(db):
    assert make_registry(risk=Risk.WRITE).get("echo").needs_approval
    assert not make_registry(risk=Risk.READ).get("echo").needs_approval


def test_duplicate_registration_fails(db):
    reg = make_registry()
    with pytest.raises(ValueError, match="already registered"):
        reg.register(reg.get("echo"))


def test_standalone_call_is_traced_as_a_run(db):
    make_registry().call("echo", {"text": "hi"})
    assert repo.list_runs(kind="tool_call")[0].status == "succeeded"


def test_failed_tool_call_is_visible_in_the_trace(db):
    def handler(_args):
        raise ExecutionError("bad ref")

    make_registry(handler).call("echo", {"text": "hi"})
    run = repo.list_runs(kind="tool_call")[0]
    assert run.status == "failed" and "bad ref" in run.error


def test_inside_an_agent_run_it_becomes_a_span(db):
    with start_run("agent_task") as run:
        make_registry().call("echo", {"text": "hi"})
    spans = repo.get_spans(run.id)
    assert [(s.kind, s.name) for s in spans] == [("tool", "echo")]
    assert repo.list_runs(kind="tool_call") == []
```

### `tests/unit/test_qa_tools.py`

```python
from typing import get_args

import pytest

from qa_platform.execution.models import CaseResult, RunResult
from qa_platform.execution.spec import BROWSERS, SHOTS, SUITES, TARGET_PATHS
from qa_platform.knowledge.models import RetrievedChunk
from qa_platform.knowledge.rag import Citation, RagAnswer
from qa_platform.tools.qa_tools import RunTestsArgs, Services, build_registry

pytestmark = pytest.mark.unit
RUN_ID = "a" * 32


def make_result(status="failed"):
    cases = [
        CaseResult("tests/ui/test_a.py::test_ok", "passed", 0.1),
        CaseResult("tests/ui/test_a.py::test_bad", "failed", 0.2, "assert 1 == 2", "E assert 1==2"),
    ]
    return RunResult(
        run_id=RUN_ID, status=status, exit_code=1, duration_s=1.5, commit="b" * 40,
        ref="HEAD", command=["x"], cases=cases,
    )


class FakeExecution:
    def __init__(self):
        self.specs = []
        self.stored = {RUN_ID: make_result().to_dict()}
        self.tests = [
            "tests/ui/test_a.py::test_one", "tests/ui/test_a.py::test_two",
            "tests/api/test_b.py::test_three",
        ]

    def run_tests(self, spec):
        self.specs.append(spec)
        return make_result()

    def list_tests(self, spec):
        self.specs.append(spec)
        return self.tests

    def get_result(self, run_id):
        return self.stored.get(run_id)


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, query, top_k=None, source_type=None):
        return self.chunks


class FakeRag:
    def ask(self, question, top_k=None, source_type=None):
        cite = Citation(1, "a.md", "Codes", "snippet")
        return RagAnswer("r1", question, "Use 404 [1].", [cite])


@pytest.fixture
def ex():
    return FakeExecution()


def registry(ex, chunks=()):
    services = Services(
        execution=lambda: ex, retriever=lambda: FakeRetriever(list(chunks)), rag=lambda: FakeRag()
    )
    return build_registry(services)


def test_catalogue_and_risk_levels(ex):
    reg = registry(ex)
    assert reg.names() == [
        "search_knowledge", "ask_knowledge", "list_tests", "run_tests", "get_run_result"
    ]
    assert reg.get("run_tests").risk.value == "execute"
    assert reg.get("search_knowledge").risk.value == "read"


def test_schema_literals_match_the_execution_allowlists():
    fields = RunTestsArgs.model_fields
    assert set(get_args(fields["suite"].annotation)) == set(SUITES)
    assert set(get_args(fields["browser"].annotation)) == set(BROWSERS)
    assert set(get_args(fields["shots"].annotation)) == set(SHOTS)
    assert set(get_args(fields["target"].annotation)) == set(TARGET_PATHS)


def test_failing_tests_are_data_not_a_tool_error(ex):
    result = registry(ex).call("run_tests", {"suite": "smoke", "env": "qa"})
    assert result.ok
    assert result.data["status"] == "failed"
    assert result.data["failures"][0]["test"] == "tests/ui/test_a.py::test_bad"
    assert (ex.specs[0].suite, ex.specs[0].env, ex.specs[0].browser) == ("smoke", "qa", "chromium")


def test_invalid_enum_never_reaches_the_service(ex):
    result = registry(ex).call("run_tests", {"suite": "nightly"})
    assert result.error.code == "invalid_arguments" and "suite" in result.error.message
    assert ex.specs == []


def test_get_run_result_summary_detail_and_errors(ex):
    reg = registry(ex)
    summary = reg.call("get_run_result", {"run_id": RUN_ID})
    assert summary.data["failed"] == 1 and summary.data["commit"] == "b" * 8

    detail = reg.call("get_run_result",
                      {"run_id": RUN_ID, "nodeid": "tests/ui/test_a.py::test_bad"})
    assert detail.data["detail"] == "E assert 1==2"

    assert reg.call("get_run_result", {"run_id": "c" * 32}).error.code == "not_found"
    missing = reg.call("get_run_result", {"run_id": RUN_ID, "nodeid": "tests/x.py::nope"})
    assert missing.error.code == "not_found"
    assert reg.call("get_run_result", {"run_id": "../../etc"}).error.code == "invalid_arguments"


def test_list_tests_groups_by_file(ex):
    data = registry(ex).call("list_tests", {"target": "all"}).data
    assert data["total"] == 3 and not data["truncated"]
    assert data["by_file"] == {"tests/ui/test_a.py": 2, "tests/api/test_b.py": 1}


def test_search_trims_passages(ex):
    chunk = RetrievedChunk("1", "x" * 5000, "a.md", "requirements", "H", 0.5)
    data = registry(ex, [chunk]).call("search_knowledge", {"query": "login"}).data
    assert data["count"] == 1 and len(data["results"][0]["text"]) == 700


def test_search_with_no_hits_explains_itself(ex):
    data = registry(ex).call("search_knowledge", {"query": "anything"}).data
    assert data["count"] == 0 and "hint" in data


def test_ask_knowledge_returns_citations(ex):
    data = registry(ex).call("ask_knowledge", {"question": "Which code is not found?"}).data
    assert data["citations"][0]["source"] == "a.md" and data["abstained"] is False
```

### `tests/unit/test_tools_adapter.py`

```python
import json

import pytest

from qa_platform.tools.langchain_adapter import to_langchain_tools
from tests.unit.test_tools_registry import make_registry

pytestmark = pytest.mark.unit


def test_langchain_tools_mirror_the_registry(db):
    tools = to_langchain_tools(make_registry())
    assert [t.name for t in tools] == ["echo"]
    assert "Echo" in tools[0].description
    assert json.loads(tools[0].invoke({"text": "hi"})) == {"ok": True, "data": {"echo": "hi"}}


def test_allowlist_hides_tools(db):
    assert to_langchain_tools(make_registry(), allowed=set()) == []
```

### `tests/unit/test_mcp_server.py`

```python
import asyncio
import json

import pytest
from mcp.shared.memory import create_connected_server_and_client_session
from pydantic import Field

from qa_platform.core.errors import ConfigurationError
from qa_platform.mcp_server.server import create_server, resolve_allowed
from qa_platform.tools.base import Risk, ToolArgs, ToolFailure, ToolSpec
from qa_platform.tools.registry import ToolRegistry

pytestmark = pytest.mark.unit


class EchoArgs(ToolArgs):
    text: str = Field(min_length=1)
    times: int = Field(1, ge=1, le=3)


class NoArgs(ToolArgs):
    pass


def _missing(_args):
    raise ToolFailure("not_found", "nothing here", hint="try again")


def make_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(ToolSpec("echo", "Echo.", EchoArgs, lambda a: {"echo": a.text}, Risk.READ))
    reg.register(ToolSpec("run", "Runs.", NoArgs, lambda a: {"ran": True}, Risk.EXECUTE))
    reg.register(ToolSpec("missing", "Fails.", NoArgs, _missing, Risk.READ))
    return reg


def with_client(server, action):
    async def runner():
        async with create_connected_server_and_client_session(server) as session:
            return await action(session)

    return asyncio.run(runner())


def test_lists_tools_with_schemas_and_safety_hints(db):
    server = create_server(make_registry(), allowed={"echo", "run"}, max_concurrent=1)
    tools = {t.name: t for t in with_client(server, lambda s: s.list_tools()).tools}
    assert set(tools) == {"echo", "run"}
    assert tools["echo"].annotations.readOnlyHint is True
    assert tools["run"].annotations.readOnlyHint is False
    assert tools["echo"].inputSchema["additionalProperties"] is False


def test_success_returns_json_text(db):
    server = create_server(make_registry(), max_concurrent=1)
    result = with_client(server, lambda s: s.call_tool("echo", {"text": "hi"}))
    assert not result.isError
    assert json.loads(result.content[0].text) == {"ok": True, "data": {"echo": "hi"}}


def test_tool_failures_are_errors_with_a_structured_body(db):
    server = create_server(make_registry(), max_concurrent=1)
    result = with_client(server, lambda s: s.call_tool("missing", {}))
    body = json.loads(result.content[0].text)
    assert result.isError
    assert body["error"]["code"] == "not_found" and body["error"]["hint"] == "try again"


def test_invalid_arguments_are_rejected(db):
    server = create_server(make_registry(), max_concurrent=1)
    result = with_client(server, lambda s: s.call_tool("echo", {"text": "hi", "times": 9}))
    assert result.isError


def test_hidden_tools_cannot_be_called(db):
    server = create_server(make_registry(), allowed={"echo"}, max_concurrent=1)
    result = with_client(server, lambda s: s.call_tool("run", {}))
    assert result.isError
    assert json.loads(result.content[0].text)["error"]["code"] == "unknown_tool"


def test_resolve_allowed_defaults_read_only_and_unknown_names():
    reg = make_registry()
    assert resolve_allowed(reg, [], False) == {"echo", "run", "missing"}
    assert resolve_allowed(reg, [], True) == {"echo", "missing"}
    assert resolve_allowed(reg, ["run", "echo"], True) == {"echo"}
    with pytest.raises(ConfigurationError, match="nope"):
        resolve_allowed(reg, ["nope"], False)
```

In `tests/unit/test_execution_service.py`, append:

```python
def test_list_tests_returns_selected_node_ids(exec_service):
    ids = exec_service.list_tests(RunSpec(target="ui", suite="smoke"))
    assert len(ids) == 3
    assert "tests/ui/test_login.py::test_valid_login" in ids
    assert not any(exec_service.workspaces.root.iterdir())


def test_list_tests_empty_selection_is_an_empty_list(exec_service):
    assert exec_service.list_tests(RunSpec(target="api", suite="login")) == []
```

---

## 7. Verification & Run Commands

```bash
ruff check src tests --fix && ruff format src tests
pytest -m unit
```

Testing via CLI and MCP demo:

```bash
python -m qa_platform.cli tools
python -m qa_platform.cli call-tool search_knowledge --args '{"query": "TC-LOGIN-004", "top_k": 2}'
python -m qa_platform.cli call-tool list_tests --args '{"target": "ui", "suite": "smoke"}'
python -m qa_platform.cli call-tool run_tests --args '{"target": "ui", "suite": "smoke", "env": "qa"}'
python -m qa_platform.cli call-tool run_tests --args '{"suite": "nightly"}'
python -m qa_platform.cli call-tool get_run_result --args '{"run_id": "<run_id from above>"}'
make mcp-demo
```

Save checkpoint commit:

```bash
make lint && make test
git add . && git commit -m "Phase 5: tool registry and MCP server"
```

---

## 8. Section 7: Interview Notes for Phase 5

* **"What is MCP?"**  
  An open protocol that standardises how an AI application discovers and calls tools (and reads resources and prompts) from separate servers over JSON-RPC[cite: 6]. A host runs a client, the client connects to servers, and the server advertises tools with JSON schemas[cite: 6]. It is to AI tools what LSP is to editors: write the integration once, use it from any compatible host[cite: 6].

* **"MCP vs function calling?"**  
  Function calling is a model capability: the model emits a structured call[cite: 6]. MCP is a protocol between the application and tool providers, saying where tools come from and how they are invoked[cite: 6]. The two combine: the host lists MCP tools, passes them to the model as function definitions, and executes the model's calls through MCP[cite: 6].

* **"Why expose the same tools in-process and over MCP?"**  
  In-process (LangChain adapter) is faster and simpler for our own agent[cite: 6]. MCP lets other hosts reuse the same tools[cite: 6]. One registry guarantees they behave identically, so our evals reflect production[cite: 6].

* **"How do you design good tools?"**  
  Few, outcome-oriented tools, not an API mirror[cite: 6]. The description is a prompt, so it says when to use the tool and how to read the result[cite: 6]. Strict schemas reject invented arguments[cite: 6]. Outputs are small, redacted and structured[cite: 6]. Errors carry code, retryable and hint so the model can recover[cite: 6].

* **"How do you handle tool errors?"**  
  Three tiers: Invalid arguments are retryable, with a message listing exactly what's wrong[cite: 6]. Known operational errors are mapped to stable codes[cite: 6]. Unknown bugs return only the exception type, with details logged and redacted, because exception text can hold secrets[cite: 6]. A failing test run is not a tool error[cite: 6].

* **"What are the security risks of MCP?"**  
  Tool descriptions and tool outputs both reach the model, so a malicious server can inject instructions (tool poisoning) and a malicious document can try to steer calls[cite: 6]. Mitigations here: tool allowlists, a read-only mode, risk levels with approval for writes, argument allowlists with no shell, a scrubbed environment, output redaction, and a concurrency cap[cite: 6]. For remote servers you add authentication, TLS and per-user authorisation[cite: 6].

* **"Why must stdio servers never print to stdout?"**  
  `stdout` is the protocol stream[cite: 6]. One stray line corrupts the JSON-RPC framing[cite: 6]. That's why the logger writes to `stderr`[cite: 6].

* **"Why asyncio.to_thread?"**  
  The MCP server is async, while test runs block for minutes[cite: 6]. Blocking inside an `async def` freezes everything, including `tools/list`[cite: 6].

* **"How would you scale it?"**  
  Move to Streamable HTTP behind authentication, run the execution tool as a job queue, add per-tenant rate limits, and keep the registry unchanged[cite: 6].

---

## 9. Section 8: Known Limits & Action Items

### Known Limits

* **Possible Duplicate Spans in Traces:** When LangChain invokes a tool, the callback handler records a tool span and our registry records another[cite: 6]. Phase 6 de-duplicates this[cite: 6].
* **LangChain Pre-Validation:** LangChain validates arguments before our registry sees them[cite: 6]. A malformed call from the agent may therefore get LangChain's error format, not ours[cite: 6]. Phase 6 routes validation errors through our contract[cite: 6].
* **Nested Execution Spans:** `ask_knowledge` starts a nested `rag_query` run, so its spans appear under their own run ID (returned as `run_id`), not under the tool span[cite: 6].
* **No Transport-Level Authentication:** No authentication on `stdio`: the caller is whoever launched the process[cite: 6]. Fine locally, not for a shared server[cite: 6].
* **Committed Code Constraint:** `list_tests` lists committed tests only, like `run_tests`[cite: 6].
* **Unused MCP Primitives:** MCP resources and prompts aren't used yet[cite: 6]. Exposing the knowledge base as resources is a natural extension[cite: 6].
* **User Permission Inheritence:** `stdio` inherits your OS user's rights[cite: 6]. Tool safety comes from the allowlists, not from the transport[cite: 6].

### Your Tasks

1. **Build & Verify:** Apply everything and get `make lint && make test` green[cite: 6].
2. **Execute Tool Experiments:** Run the CLI and `make mcp-demo` experiments, especially the typo and read-only ones[cite: 6].
3. **Practice Tool Descriptions:** Write the descriptions of the five tools from memory, then compare them with the specification[cite: 6]. Notice what each one tells the model: when to use it, what to do next, how to read the result[cite: 6].
4. **Trace Error Inspection:** Open trace for a failed `call-tool` and find where the error code you saw in the output is stored[cite: 6].