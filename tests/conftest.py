import math
import re
import subprocess
import sys
import zlib
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from qdrant_client import QdrantClient

from qa_platform.core.settings import get_settings
from qa_platform.execution.service import ExecutionService
from qa_platform.execution.workspace import WorkspaceManager
from qa_platform.knowledge.store import KnowledgeStore
from qa_platform.storage.db import init_db, reset_db_caches

FAKE_CONFTEST = """\
def pytest_addoption(parser):
    parser.addoption("--env", default=None)
    parser.addoption("--browser", action="append", default=[])
    parser.addoption("--shots", default="failure")
    parser.addoption("--common-cases", default=None)
"""

FAKE_FILES = {
    ".gitignore": ".env\nreports/\n",
    "pytest.ini": "[pytest]\nmarkers =\n    smoke: s\n    regression: r\n"
    "    login: l\n    api: a\n",
    "conftest.py": FAKE_CONFTEST,
    "config/environments/qa.yaml": "name: qa\n",
    "config/environments/dev.yaml": "name: dev\n",
    "tests/ui/test_login.py": (
        "from pathlib import Path\n\nimport pytest\n\n\n"
        "@pytest.mark.smoke\ndef test_valid_login():\n"
        "    Path('reports').mkdir(exist_ok=True)\n"
        "    Path('reports/hello.txt').write_text('hi')\n\n\n"
        "@pytest.mark.regression\ndef test_always_fails():\n"
        "    assert 1 == 2, 'expected 1 but was 2'\n\n\n"
        "class TestGroup:\n"
        "    @pytest.mark.smoke\n"
        "    @pytest.mark.parametrize('n', [1, 2])\n"
        "    def test_param(self, n):\n"
        "        assert n > 0\n"
    ),
    "tests/ui/test_envcheck.py": (
        "import os\n\nimport pytest\n\n\n@pytest.mark.regression\n"
        "def test_environment_is_scrubbed():\n"
        "    assert 'QAP_API_KEY' not in os.environ\n"
        "    assert 'OPENAI_API_KEY' not in os.environ\n"
        "    assert os.environ.get('FROM_DOTENV') == 'yes'\n"
        "    assert os.environ.get('PASSED_THROUGH') == '1'\n"
    ),
    "tests/ui/test_slow.py": (
        "import time\n\nimport pytest\n\n\n@pytest.mark.login\n"
        "def test_slow():\n    time.sleep(60)\n"
    ),
    "tests/api/test_api.py": (
        "import pytest\n\npytestmark = pytest.mark.api\n\n\n"
        "@pytest.mark.smoke\ndef test_api_ok():\n    pass\n"
    ),
}


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def target_repo(tmp_path):
    """A small committed git repo that looks like your automation framework."""
    repo = tmp_path / "target"
    for rel, text in FAKE_FILES.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    (repo / ".env").write_text("FROM_DOTENV=yes\n")  # ignored by git, like yours
    return repo


@pytest.fixture
def exec_service(target_repo, tmp_path, db, monkeypatch):
    monkeypatch.setenv("QAP_API_KEY", "should-not-leak")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("PASSED_THROUGH", "1")
    return ExecutionService(
        repo=target_repo,
        python=Path(sys.executable),
        workspaces=WorkspaceManager(target_repo, tmp_path / "ws"),
        runs_dir=tmp_path / "runs",
        default_timeout_s=120,
        passthrough=("PASSED_THROUGH",),
    )


@pytest.fixture
def db(tmp_path, monkeypatch):
    """A fresh empty SQLite database per test."""
    monkeypatch.setenv("QAP_DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("QAP_TRACING_ENABLED", "true")
    get_settings.cache_clear()
    reset_db_caches()
    init_db()
    yield
    reset_db_caches()
    get_settings.cache_clear()


class HashEmbeddings(Embeddings):
    """Deterministic bag-of-words embeddings: similar words give similar vectors."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            vec[zlib.crc32(word.encode()) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class StubLLM:
    """Returns a fixed reply and records what it was asked."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list = []

    def invoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content=self.reply)


@pytest.fixture
def stub_llm():
    return StubLLM


@pytest.fixture
def store():
    client = QdrantClient(":memory:")
    s = KnowledgeStore(client, HashEmbeddings(), "test_collection")
    s.ensure_collection()
    yield s
    client.close()


@pytest.fixture
def kb_dir(tmp_path):
    root = tmp_path / "kb"
    (root / "requirements").mkdir(parents=True)
    (root / "testcases").mkdir()
    (root / "requirements" / "login.md").write_text(
        "# Login\n\n## Valid credentials\nA standard user lands on the inventory page.\n\n"
        "## Locked users\nA locked out user sees: Sorry, this user has been locked out.\n\n"
        "## Missing fields\nAn empty username shows Username is required.\n"
    )
    (root / "requirements" / "checkout.md").write_text(
        "# Checkout\n\n## Shipping information\nFirst name, last name and postal code "
        "are mandatory.\n\n## Order summary\nItem total, tax and total price are shown.\n"
    )
    (root / "testcases" / "cases.md").write_text(
        "# Test cases\n\n## TC-LOGIN-004\nVerify that a blocked account cannot sign in.\n\n"
        "## TC-CART-001\nAdd the backpack to the cart and verify the badge shows 1.\n"
    )
    return root
