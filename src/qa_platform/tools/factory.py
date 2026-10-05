"""The real, settings-driven registry (built once per process)."""

from __future__ import annotations

from functools import lru_cache

from qa_platform.core.settings import get_settings
from qa_platform.execution.factory import get_change_service, get_execution_service
from qa_platform.knowledge.factory import get_rag_service, get_retriever
from qa_platform.tools.qa_tools import Services, build_registry
from qa_platform.tools.registry import ToolRegistry


@lru_cache(maxsize=1)
def get_registry() -> ToolRegistry:
    services = Services(
        execution=get_execution_service,
        retriever=get_retriever,
        rag=get_rag_service,
        changes=get_change_service,
    )
    return build_registry(services, get_settings().tool_output_max_chars)
