import json

import pytest
from tests.unit.test_tools_registry import make_registry

from qa_platform.tools.langchain_adapter import to_langchain_tools

pytestmark = pytest.mark.unit


def test_langchain_tools_mirror_the_registry(db):
    tools = to_langchain_tools(make_registry())
    assert [t.name for t in tools] == ["echo"]
    assert "Echo" in tools[0].description
    assert json.loads(tools[0].invoke({"text": "hi"})) == {"ok": True, "data": {"echo": "hi"}}


def test_allowlist_hides_tools(db):
    assert to_langchain_tools(make_registry(), allowed=set()) == []
