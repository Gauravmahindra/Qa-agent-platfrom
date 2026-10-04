"""Turns a RunSpec into a safe command line and a scrubbed environment."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

from dotenv import dotenv_values

from qa_platform.core.errors import ExecutionError
from qa_platform.execution.models import RunSpec
from qa_platform.execution.workspace import REF_PATTERN

TARGET_PATHS = {"ui": ["tests/ui"], "api": ["tests/api"], "all": []}
SUITES = ("smoke", "regression", "login", "all")
BROWSERS = ("chromium", "firefox", "webkit")
SHOTS = ("off", "failure", "success", "all")

_ENV_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,30}$")
_KEYWORD = re.compile(r"^[A-Za-z0-9_(][A-Za-z0-9_\[\]\-\. ()]{0,119}$")
_NODE_ID = re.compile(r"^tests/[A-Za-z0-9_./-]+\.py(::[A-Za-z0-9_\[\]\-\.]+)*$")

BASE_ENV_KEYS = (
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TMPDIR",
    "TEMP",
    "TMP",
    "TERM",
    "SYSTEMROOT",
    "USERPROFILE",
    "XDG_CACHE_HOME",
    "PLAYWRIGHT_BROWSERS_PATH",
)


def validate_spec(spec: RunSpec, available_envs: list[str] | None, max_workers: int) -> None:
    problems: list[str] = []
    if spec.target not in TARGET_PATHS:
        problems.append(f"target must be one of {sorted(TARGET_PATHS)}")
    if spec.suite not in SUITES:
        problems.append(f"suite must be one of {list(SUITES)}")
    if spec.browser not in BROWSERS:
        problems.append(f"browser must be one of {list(BROWSERS)}")
    if spec.shots not in SHOTS:
        problems.append(f"shots must be one of {list(SHOTS)}")
    if not isinstance(spec.workers, int) or not 1 <= spec.workers <= max_workers:
        problems.append(f"workers must be between 1 and {max_workers}")
    if spec.timeout_s is not None and not 1 <= spec.timeout_s <= 3600:
        problems.append("timeout_s must be between 1 and 3600")
    if spec.env is not None:
        if not _ENV_NAME.match(spec.env):
            problems.append(f"invalid env name {spec.env!r}")
        elif available_envs is not None and spec.env not in available_envs:
            problems.append(f"env '{spec.env}' is not available. Choose from {available_envs}")
    if spec.keyword is not None and not _KEYWORD.match(spec.keyword):
        problems.append(f"invalid keyword expression {spec.keyword!r}")
    for node_id in spec.node_ids:
        file_part = node_id.split("::", 1)[0]
        if not _NODE_ID.match(node_id) or ".." in file_part.split("/"):
            problems.append(f"invalid node id {node_id!r}")
    if spec.ref is not None and not REF_PATTERN.match(spec.ref):
        problems.append(f"invalid ref {spec.ref!r}")
    if problems:
        raise ExecutionError("Invalid run request: " + "; ".join(problems))


def build_command(spec: RunSpec, python: Path, junit_path: Path) -> list[str]:
    cmd = [
        str(python),
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        "--color=no",
        "-o",
        "junit_family=xunit2",
        f"--junitxml={junit_path}",
    ]
    if spec.suite != "all":
        cmd += ["-m", spec.suite]
    if spec.env:
        cmd += ["--env", spec.env]
    if spec.target in ("ui", "all"):
        cmd += ["--browser", spec.browser, "--shots", spec.shots]
    if spec.common_cases:
        cmd += ["--common-cases", "true"]
    if spec.workers > 1:
        cmd += ["-n", str(spec.workers)]
    if spec.keyword:
        cmd += ["-k", spec.keyword]
    cmd += list(spec.node_ids) or TARGET_PATHS[spec.target]
    return cmd


def build_env(
    repo: Path,
    python: Path,
    passthrough: Iterable[str] = (),
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """An allowlisted environment: the platform's own secrets never reach the tests."""
    source = os.environ if environ is None else environ
    env = {key: source[key] for key in BASE_ENV_KEYS if key in source}
    dotenv = repo / ".env"
    if dotenv.is_file():
        env.update({k: v for k, v in dotenv_values(dotenv).items() if v is not None})
    env.update({name: source[name] for name in passthrough if name in source})
    env["PATH"] = os.pathsep.join(p for p in (str(python.parent), env.get("PATH", "")) if p)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def build_collect_command(spec: RunSpec, python: Path) -> list[str]:
    cmd = [
        str(python),
        "-m",
        "pytest",
        "--collect-only",
        "-q",
        "-p",
        "no:cacheprovider",
        "--color=no",
    ]
    if spec.suite != "all":
        cmd += ["-m", spec.suite]
    if spec.env:
        cmd += ["--env", spec.env]
    if spec.keyword:
        cmd += ["-k", spec.keyword]
    return cmd + TARGET_PATHS[spec.target]
