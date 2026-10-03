import pytest

from qa_platform.core.redaction import sanitize

pytestmark = pytest.mark.unit


def test_sensitive_keys_are_masked_recursively():
    data = {"user": "a", "password": "p", "nested": {"Authorization": "Bearer abc", "ok": 1}}
    out = sanitize(data)
    assert out["user"] == "a"
    assert out["password"] == "***"
    assert out["nested"]["Authorization"] == "***"
    assert out["nested"]["ok"] == 1


def test_secrets_inside_free_text_are_scrubbed():
    out = sanitize("call with sk-abcdefghijklmnopqrstuvwxyz and Bearer abc.def.ghi")
    assert "abcdefghijkl" not in out
    assert "abc.def.ghi" not in out


def test_long_text_is_truncated():
    out = sanitize("x" * 100, max_chars=10)
    assert out.startswith("x" * 10)
    assert "truncated 90 chars" in out


def test_unknown_objects_and_sets_become_json_safe_values():
    assert sorted(sanitize({1, 2})) == [1, 2]
    assert isinstance(sanitize(object()), str)
