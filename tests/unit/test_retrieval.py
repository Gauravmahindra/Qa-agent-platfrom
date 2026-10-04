import pytest

from qa_platform.knowledge.ingest import ingest
from qa_platform.knowledge.retriever import HybridRetriever, rrf, tokenize

pytestmark = pytest.mark.unit


def run_ingest(store, kb_dir, **kwargs):
    return ingest(store, kb_dir, chunk_size=800, chunk_overlap=120, **kwargs)


def test_tokenizer_keeps_identifiers_whole_and_split():
    tokens = tokenize("TC-LOGIN-004 standard_user")
    for expected in ("tc-login-004", "login", "004", "standard_user", "user"):
        assert expected in tokens


def test_rrf_rewards_agreement_between_rankings():
    scores = rrf([["a", "b", "c"], ["c", "a", "d"]])
    assert max(scores, key=scores.get) == "a"
    assert scores["a"] > scores["b"]
    assert scores["a"] > scores["d"]


def test_ingest_is_idempotent(db, store, kb_dir):
    first = run_ingest(store, kb_dir)
    count = store.count()
    assert first.indexed and not first.skipped

    second = run_ingest(store, kb_dir)
    assert second.indexed == []
    assert sorted(second.skipped) == sorted(first.indexed)
    assert store.count() == count


def test_edited_file_is_reindexed_and_old_chunks_disappear(db, store, kb_dir):
    run_ingest(store, kb_dir)
    (kb_dir / "requirements" / "login.md").write_text(
        "# Login\n\n## Only section\nCompletely new text about passwords."
    )
    report = run_ingest(store, kb_dir)

    assert report.indexed == ["requirements/login.md"]
    texts = [c.text for c in store.all_chunks()]
    assert not any("Username is required" in t for t in texts)
    assert any("Completely new text" in t for t in texts)


def test_deleted_file_is_pruned(db, store, kb_dir):
    run_ingest(store, kb_dir)
    (kb_dir / "testcases" / "cases.md").unlink()
    report = run_ingest(store, kb_dir)
    assert report.removed == ["testcases/cases.md"]
    assert "testcases/cases.md" not in store.sources()


def test_exact_identifier_is_found_by_keyword_search(db, store, kb_dir):
    run_ingest(store, kb_dir)
    results = HybridRetriever(store, candidates=10, top_k=3).retrieve("TC-LOGIN-004")
    assert results[0].source == "testcases/cases.md"
    assert "TC-LOGIN-004" in results[0].text
    assert results[0].keyword_rank == 1


def test_source_type_filter_limits_results(db, store, kb_dir):
    run_ingest(store, kb_dir)
    results = HybridRetriever(store).retrieve("login", source_type="testcases")
    assert results
    assert {r.source_type for r in results} == {"testcases"}


def test_empty_store_returns_nothing(db, store):
    assert HybridRetriever(store).retrieve("anything") == []
