import asyncio
import json

import pytest
from mcp.shared.memory import create_connected_server_and_client_session
from pydantic import Field

from qa_platform.core.errors import ConfigurationError
from qa_platform.mcp_server.server import create_server, resolve_allowed
from qa_platform.tools.base import Risk, ToolArgs, ToolFailure, ToolSpec
from qa_platform.tools.registry import ToolRegistry

pytestmark = pytest.mark.unit


class EchoArgs(ToolArgs):
    text: str = Field(min_length=1)
    times: int = Field(1, ge=1, le=3)


class NoArgs(ToolArgs):
    pass


def _missing(_args):
    raise ToolFailure("not_found", "nothing here", hint="try again")


def make_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(ToolSpec("echo", "Echo.", EchoArgs, lambda a: {"echo": a.text}, Risk.READ))
    reg.register(ToolSpec("run", "Runs.", NoArgs, lambda a: {"ran": True}, Risk.EXECUTE))
    reg.register(ToolSpec("missing", "Fails.", NoArgs, _missing, Risk.READ))
    return reg


def with_client(server, action):
    async def runner():
        async with create_connected_server_and_client_session(server) as session:
            return await action(session)

    return asyncio.run(runner())


def test_lists_tools_with_schemas_and_safety_hints(db):
    server = create_server(make_registry(), allowed={"echo", "run"}, max_concurrent=1)
    tools = {t.name: t for t in with_client(server, lambda s: s.list_tools()).tools}
    assert set(tools) == {"echo", "run"}
    assert tools["echo"].annotations.readOnlyHint is True
    assert tools["run"].annotations.readOnlyHint is False
    assert tools["echo"].inputSchema["additionalProperties"] is False


def test_success_returns_json_text(db):
    server = create_server(make_registry(), max_concurrent=1)
    result = with_client(server, lambda s: s.call_tool("echo", {"text": "hi"}))
    assert not result.isError
    assert json.loads(result.content[0].text) == {"ok": True, "data": {"echo": "hi"}}


def test_tool_failures_are_errors_with_a_structured_body(db):
    server = create_server(make_registry(), max_concurrent=1)
    result = with_client(server, lambda s: s.call_tool("missing", {}))
    body = json.loads(result.content[0].text)
    assert result.isError
    assert body["error"]["code"] == "not_found" and body["error"]["hint"] == "try again"


def test_invalid_arguments_are_rejected(db):
    server = create_server(make_registry(), max_concurrent=1)
    result = with_client(server, lambda s: s.call_tool("echo", {"text": "hi", "times": 9}))
    assert result.isError  # caught by the SDK's schema check or by our own validation


def test_hidden_tools_cannot_be_called(db):
    server = create_server(make_registry(), allowed={"echo"}, max_concurrent=1)
    result = with_client(server, lambda s: s.call_tool("run", {}))
    assert result.isError
    assert json.loads(result.content[0].text)["error"]["code"] == "unknown_tool"


def test_resolve_allowed_defaults_read_only_and_unknown_names():
    reg = make_registry()
    assert resolve_allowed(reg, [], False) == {"echo", "run", "missing"}
    assert resolve_allowed(reg, [], True) == {"echo", "missing"}
    assert resolve_allowed(reg, ["run", "echo"], True) == {"echo"}
    with pytest.raises(ConfigurationError, match="nope"):
        resolve_allowed(reg, ["nope"], False)


def test_write_tools_are_hidden_from_mcp_unless_enabled():
    reg = make_registry()
    reg.register(ToolSpec("save", "Saves.", NoArgs, lambda a: {}, Risk.WRITE))
    assert "save" not in resolve_allowed(reg, [], False)
    assert "save" in resolve_allowed(reg, [], False, allow_write=True)
    with pytest.raises(ConfigurationError, match="write risk"):
        resolve_allowed(reg, ["save"], False)
