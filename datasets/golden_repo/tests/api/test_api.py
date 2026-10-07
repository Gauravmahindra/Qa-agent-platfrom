# datasets/golden_repo/tests/api/test_api.py
import pytest

pytestmark = pytest.mark.api


@pytest.mark.smoke
def test_api_ok():
    assert True