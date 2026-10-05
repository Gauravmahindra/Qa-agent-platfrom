"""Tool contracts: how a capability is described, called, and how it fails."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator


class Risk(StrEnum):
    READ = "read"  # no side effects
    EXECUTE = "execute"  # runs code or tests: bounded side effects, no persistent edits
    WRITE = "write"  # changes the automation repo: needs human approval (Phase 7)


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
        err = {
            "code": self.error.code,
            "message": self.error.message,
            "retryable": self.error.retryable,
        }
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
    description: str  # this text IS a prompt: the model reads it to choose
    args_model: type[ToolArgs]
    handler: Callable[[Any], Any]
    risk: Risk = Risk.READ
    preview: Callable[[Any], str] | None = None

    @property
    def needs_approval(self) -> bool:
        return self.risk is Risk.WRITE

    def input_schema(self) -> dict[str, Any]:
        return self.args_model.model_json_schema()
