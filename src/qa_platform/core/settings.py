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
    tracing_enabled: bool = True
    trace_max_chars: int = 4000


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()