# datasets/golden_repo/tests/broken/test_collect_error.py
import module_that_does_not_exist_xyz  # noqa: F401


def test_never_runs():
    pass