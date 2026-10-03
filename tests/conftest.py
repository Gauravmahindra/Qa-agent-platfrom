import pytest

from qa_platform.core.settings import get_settings
from qa_platform.storage.db import init_db, reset_db_caches


@pytest.fixture
def db(tmp_path, monkeypatch):
    """A fresh empty SQLite database per test."""
    monkeypatch.setenv("QAP_DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("QAP_TRACING_ENABLED", "true")
    get_settings.cache_clear()
    reset_db_caches()
    init_db()
    yield
    reset_db_caches()
    get_settings.cache_clear()
