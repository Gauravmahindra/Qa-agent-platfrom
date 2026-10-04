"""Adapter 1: the registry as LangChain tools (used by the Phase 6 agent)."""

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
