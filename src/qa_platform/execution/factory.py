"""Builds the settings-driven ExecutionService once per process."""

from __future__ import annotations

from functools import lru_cache

from qa_platform.core.errors import ConfigurationError
from qa_platform.core.settings import get_settings
from qa_platform.execution.changes import ChangeService
from qa_platform.execution.service import ExecutionService
from qa_platform.execution.workspace import WorkspaceManager


@lru_cache(maxsize=1)
def get_execution_service() -> ExecutionService:
    s = get_settings()
    if not s.target_repo:
        raise ConfigurationError("QAP_TARGET_REPO is not set (path to your automation repo).")
    if not s.target_python:
        raise ConfigurationError("QAP_TARGET_PYTHON is not set (the repo's venv python).")
    repo = s.target_repo.expanduser().resolve()
    python = s.target_python.expanduser().absolute()  # absolute, NOT resolved: keep the venv
    if not python.exists():
        raise ConfigurationError(f"QAP_TARGET_PYTHON does not exist: {python}")
    names = [n.strip() for n in s.runner_env_passthrough.split(",") if n.strip()]
    return ExecutionService(
        repo=repo,
        python=python,
        workspaces=WorkspaceManager(repo, s.workspace_root, keep=s.keep_workspaces),
        runs_dir=s.runs_dir.resolve(),
        default_ref=s.target_ref,
        default_timeout_s=s.run_timeout_s,
        max_workers=s.max_workers,
        passthrough=names,
        artifact_max_mb=s.artifact_max_mb,
    )


@lru_cache(maxsize=1)
def get_change_service() -> ChangeService:
    s = get_settings()
    return ChangeService(get_execution_service(), s.proposals_dir.resolve())


def reset_execution_caches() -> None:
    get_execution_service.cache_clear()
    get_change_service.cache_clear()
