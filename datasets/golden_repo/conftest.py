# datasets/golden_repo/conftest.py
def pytest_addoption(parser):
    parser.addoption("--env", default=None)
    parser.addoption("--browser", action="append", default=[])
    parser.addoption("--shots", default="failure")
    parser.addoption("--common-cases", default=None)