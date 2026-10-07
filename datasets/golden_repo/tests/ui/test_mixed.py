# datasets/golden_repo/tests/ui/test_mixed.py
import pytest


@pytest.mark.regression
def test_fail_assertion():
    assert 1 == 2, "expected 1 but was 2"


@pytest.mark.regression
def test_ok():
    assert True


@pytest.mark.regression
@pytest.mark.skip(reason="intentionally skipped")
def test_skipped():
    assert False