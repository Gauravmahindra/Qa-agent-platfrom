"""Loads versioned prompt files from configs/prompts/."""

from __future__ import annotations

from functools import cache
from pathlib import Path

from qa_platform.core.errors import ConfigurationError

PROMPT_DIR = Path(__file__).resolve().parents[3] / "configs" / "prompts"


@cache
def load_prompt(name: str) -> str:
    path = PROMPT_DIR / f"{name}.md"
    if not path.exists():
        raise ConfigurationError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()
