# datasets/golden_repo/tests/ui/test_slow.py
import time

import pytest


@pytest.mark.login
def test_sleep():
    time.sleep(30)