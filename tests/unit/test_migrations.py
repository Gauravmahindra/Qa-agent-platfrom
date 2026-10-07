import pytest
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext

from qa_platform.core.errors import ConfigurationError
from qa_platform.core.settings import get_settings
from qa_platform.storage.db import get_engine, init_db, reset_db_caches
from qa_platform.storage.migrate import head_revision, is_current, stamp_head, upgrade_to_head
from qa_platform.storage.models import Base

pytestmark = pytest.mark.unit


def use_database(monkeypatch, path, auto_create):
    monkeypatch.setenv("QAP_DATABASE_URL", f"sqlite:///{path}")
    monkeypatch.setenv("QAP_DB_AUTO_CREATE", auto_create)
    get_settings.cache_clear()
    reset_db_caches()


@pytest.fixture(autouse=True)
def _clean_caches():
    yield
    reset_db_caches()
    get_settings.cache_clear()


def test_a_database_without_migrations_is_refused_in_production_mode(tmp_path, monkeypatch):
    use_database(monkeypatch, tmp_path / "a.db", "false")
    with pytest.raises(ConfigurationError, match="migrate"):
        init_db()


def test_migrations_build_exactly_the_schema_the_models_declare(tmp_path, monkeypatch):
    use_database(monkeypatch, tmp_path / "b.db", "false")
    assert head_revision() is not None, "generate the baseline: alembic revision --autogenerate"
    upgrade_to_head()
    assert is_current()
    init_db()  # now accepted
    with get_engine().connect() as conn:
        context = MigrationContext.configure(conn, opts={"compare_type": True})
        diff = compare_metadata(context, Base.metadata)
    assert diff == [], f"models and migrations disagree, add a migration: {diff}"


def test_stamp_marks_an_existing_dev_database_as_current(tmp_path, monkeypatch):
    use_database(monkeypatch, tmp_path / "c.db", "true")
    init_db()  # dev style: create_all
    assert not is_current()
    stamp_head()
    assert is_current()
