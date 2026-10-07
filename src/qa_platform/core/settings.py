"""Typed, validated configuration. Every variable is prefixed QAP_."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="QAP_", env_file=".env", extra="ignore")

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

    # empty qdrant_url = embedded local mode stored in qdrant_path
    qdrant_url: str = ""
    qdrant_path: Path = Path(".data/qdrant")
    qdrant_collection: str = "qa_knowledge"

    knowledge_dir: Path = Path("knowledge_base")
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_top_k: int = 5
    retrieval_candidates: int = 20
    rerank_provider: str = "none"  # none | cross_encoder
    rerank_model: str = "BAAI/bge-reranker-base"
    rag_max_context_chars: int = 6000

    api_key: SecretStr = SecretStr("")  # empty = no auth (dev only)
    database_url: str = "sqlite:///.data/qap.db"
    target_repo: Path | None = None
    tracing_enabled: bool = True
    trace_max_chars: int = 4000

    target_python: Path | None = None  # the target repo's venv python
    target_ref: str = "HEAD"
    workspace_root: Path = Path(".data/workspaces")
    runs_dir: Path = Path(".data/runs")
    run_timeout_s: int = 900
    max_workers: int = 4
    runner_env_passthrough: str = ""  # comma-separated variable names
    keep_workspaces: bool = False  # keep worktrees for debugging
    artifact_max_mb: int = 200

    mcp_tools: str = ""  # comma-separated allowlist; empty = all tools
    mcp_read_only: bool = False  # expose only read-risk tools
    mcp_max_concurrent_runs: int = 2  # cap on simultaneous execute-risk calls
    tool_output_max_chars: int = 8000

    llm_num_ctx: int = 8192  # Ollama context window (its default is small)
    agent_max_steps: int = 8  # model calls per task
    agent_max_tool_calls: int = 12
    agent_max_repeat: int = 2  # the same call may run this many times
    agent_tool_output_chars: int = 4000
    agent_tools: str = ""  # comma-separated allowlist; empty = all
    agent_approval_risks: str = "write"  # risks that need a human: read,execute,write
    agent_checkpoint: str = "sqlite"  # sqlite | memory
    agent_checkpoint_path: Path = Path(".data/agent_checkpoints.db")

    proposals_dir: Path = Path(".data/proposals")
    mcp_allow_write: bool = False

    rag_prompt: str = "rag_answer.v1"
    fewshot_k: int = 0  # approved examples added to skill tasks (0 = off)
    fewshot_max_chars: int = 3000
    learning_tolerance: float = 0.05

    db_auto_create: bool = True  # False in Docker/prod: the schema comes from migrations

    @field_validator("target_repo", "target_python", mode="before")
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
