# datasets/golden_repo/tests/ui/test_pass.py
import pytest


@pytest.mark.smoke
def test_a_ok():
    assert True


@pytest.mark.smoke
def test_b_ok():
    assert 1 + 1 == 2