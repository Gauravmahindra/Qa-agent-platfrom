# datasets/golden_repo/tests/ui/test_param.py
import pytest


@pytest.mark.smoke
@pytest.mark.parametrize("n", [1, 2, 3])
def test_param(n):
    assert n > 0