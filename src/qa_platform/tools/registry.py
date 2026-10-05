"""The registry: the single entry point for every tool call, from any consumer."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx
from pydantic import ValidationError

from qa_platform.core.errors import (
    ChangeRejectedError,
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
MAX_STRING_CHARS = 6000  # (it was 2000, which would cut file contents in half).


def _validation_error(exc: ValidationError) -> ToolError:
    problems = []
    for err in exc.errors(include_url=False, include_input=False, include_context=False):
        field = ".".join(str(p) for p in err["loc"]) or "arguments"
        problems.append(f"{field}: {err['msg']}")
    return ToolError(
        "invalid_arguments",
        "; ".join(problems),
        retryable=True,
        hint="Fix the listed arguments and call the tool again.",
    )


def _map_exception(tool: str, exc: Exception) -> ToolError:
    if isinstance(exc, ToolFailure):
        return ToolError(exc.code, exc.message, exc.retryable, exc.hint)
    if isinstance(exc, ChangeRejectedError):
        return ToolError(exc.code, str(exc), exc.retryable, exc.hint)
    if isinstance(exc, InvalidRunRequestError):
        return ToolError("invalid_arguments", str(exc), True, "Correct the request and retry.")
    if isinstance(exc, ConfigurationError):
        return ToolError("not_configured", str(exc), False, "An operator must fix the setup.")
    if isinstance(exc, ExecutionError):
        return ToolError("execution_error", str(exc), False)
    if isinstance(exc, QAPlatformError):
        return ToolError("platform_error", str(exc), False)
    if isinstance(exc, ConnectionError | TimeoutError | httpx.TransportError):
        return ToolError(
            "dependency_unavailable",
            f"{type(exc).__name__}: a dependency (model server or database) is unreachable.",
            True,
            "Retry once; if it persists, report it.",
        )
    # Unknown bug: log the detail, tell the model only the type (details may hold secrets).
    log.error("tool_crashed", tool=tool, error=sanitize(f"{type(exc).__name__}: {exc}", 300))
    return ToolError(
        "internal_error",
        f"Unexpected {type(exc).__name__} inside the tool.",
        False,
        "Do not retry blindly. Report this to the operator.",
    )


@contextmanager
def _traced(spec: ToolSpec, arguments: dict[str, Any]) -> Iterator[Any]:
    """Own run when called directly (MCP, CLI); a span when called inside an agent run."""
    if current_run_id() is None:
        with start_run(
            "tool_call", input={"tool": spec.name, "args": arguments}, tags=["tool"]
        ) as run:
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
        """Never raises for tool problems: every failure comes back as a ToolResult."""
        spec = self._tools.get(name)
        if spec is None or (allowed is not None and name not in allowed):
            # Same answer for "does not exist" and "not allowed": no probing.
            return ToolResult.fail(
                ToolError(
                    "unknown_tool",
                    f"Tool '{name}' is not available. Available: {self.names(allowed)}",
                    retryable=True,
                )
            )
        try:
            args = spec.args_model.model_validate(arguments or {})
        except ValidationError as exc:
            return ToolResult.fail(_validation_error(exc))
        try:
            with _traced(spec, arguments or {}) as handle:
                data = sanitize(spec.handler(args), MAX_STRING_CHARS)  # redact on the way OUT
                handle.set_output(data)
        except Exception as exc:  # the span/run is already marked failed by now
            error = _map_exception(spec.name, exc)
            log.warning("tool_error", tool=spec.name, code=error.code)
            return ToolResult.fail(error)
        return ToolResult.success(data)

    def preview(
        self, name: str, arguments: dict[str, Any] | None, allowed: set[str] | None = None
    ) -> str | None:
        """Human-readable description of what a tool call WOULD do. Read-only, redacted."""
        spec = self._tools.get(name)
        if spec is None or spec.preview is None or (allowed is not None and name not in allowed):
            return None
        try:
            args = spec.args_model.model_validate(arguments or {})
            return sanitize(spec.preview(args), 4000)
        except Exception as exc:
            log.warning("tool_preview_failed", tool=name, error=sanitize(str(exc), 200))
            return None
