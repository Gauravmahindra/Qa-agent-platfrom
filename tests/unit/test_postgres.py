"""Runs only in CI's Postgres job (needs QAP_DATABASE_URL=postgresql+psycopg://...)."""

import os
from datetime import UTC, datetime, timedelta

import pytest

from qa_platform.core.settings import get_settings
from qa_platform.observability.tracer import span, start_run
from qa_platform.storage import repository as repo
from qa_platform.storage.db import reset_db_caches

pytestmark = pytest.mark.integration
URL = os.getenv("QAP_DATABASE_URL", "")


@pytest.mark.skipif(not URL.startswith("postgresql"), reason="needs a Postgres URL")
def test_the_repository_layer_works_on_postgres():
    get_settings.cache_clear()
    reset_db_caches()
    with (
        start_run("pg_smoke", input={"password": "hunter2"}) as run,
        span("tool", "t", input={"a": 1}) as sp,
    ):
        sp.set_output({"ok": True})

    record = repo.find_run(run.id)
    assert record is not None and record.status == "succeeded"
    assert record.input == {"password": "***"}  # redaction happens before storage
    assert repo.get_spans(run.id)[0].name == "t"

    feedback_id = repo.add_feedback(run.id, "reject")
    repo.review_feedback(feedback_id, True)
    eval_id = repo.create_eval_run("pg", "d", "v1", "sha", {})
    repo.add_eval_results(
        eval_id, [{"case_id": "c", "metric": "m", "score": 0.5, "threshold": 1.0, "passed": False}]
    )
    assert repo.eval_trend("pg", "m")[-1][2] == pytest.approx(0.5)
    since = datetime.now(UTC) - timedelta(hours=1)
    assert repo.llm_usage_since(since)["calls"] >= 0
    assert any(r.id == run.id for r in repo.runs_since(since))
