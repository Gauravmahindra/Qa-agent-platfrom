"""Alembic helpers that work from any directory (no alembic.ini lookup needed)."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory

from qa_platform.storage.db import get_engine

MIGRATIONS_DIR = Path(__file__).resolve().parents[3] / "migrations"


def alembic_config() -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
    return cfg


def head_revision() -> str | None:
    return ScriptDirectory.from_config(alembic_config()).get_current_head()


def current_revision() -> str | None:
    with get_engine().connect() as conn:
        return MigrationContext.configure(conn).get_current_revision()


def is_current() -> bool:
    return current_revision() == head_revision()


def upgrade_to_head() -> None:
    command.upgrade(alembic_config(), "head")


def stamp_head() -> None:
    """Marks an existing, already-correct database as migrated (for dev databases)."""
    command.stamp(alembic_config(), "head")
