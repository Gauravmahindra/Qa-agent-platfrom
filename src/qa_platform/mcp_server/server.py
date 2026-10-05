"""Adapter 2: the registry as an MCP server (stdio transport).

MCP in one paragraph: a HOST application (an IDE, a chat app, our agent) runs an MCP
CLIENT that connects to this SERVER over JSON-RPC. The client asks "which tools do you
have?" (tools/list) and then calls them (tools/call). We speak over stdin/stdout, so
NOTHING else may print to stdout. Logging goes to stderr.
"""

from __future__ import annotations

import asyncio
import sys

from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from qa_platform.core.errors import ConfigurationError, QAPlatformError
from qa_platform.core.logging import configure_logging, get_logger
from qa_platform.core.settings import get_settings
from qa_platform.storage.db import init_db
from qa_platform.tools.base import Risk
from qa_platform.tools.factory import get_registry
from qa_platform.tools.registry import ToolRegistry

log = get_logger(__name__)

INSTRUCTIONS = (
    "QA platform tools. Search the knowledge base before answering questions about expected "
    "behaviour. Use list_tests to find test names, run_tests to execute them, and "
    "get_run_result to read failure details."
)


class ToolCallFailed(Exception):
    """Raised so the SDK marks the MCP result isError=true. The message is our JSON error."""


def _risk(registry: ToolRegistry, name: str) -> Risk:
    spec = registry.get(name)
    assert spec is not None
    return spec.risk


def resolve_allowed(
    registry: ToolRegistry, names: list[str], read_only: bool, allow_write: bool = False
) -> set[str]:
    """Least privilege: decide which tools this server instance exposes."""
    allowed = set(names) if names else set(registry.names())
    unknown = allowed - set(registry.names())
    if unknown:
        raise ConfigurationError(f"Unknown tool(s) in QAP_MCP_TOOLS: {sorted(unknown)}")
    if not allow_write:
        writers = {n for n in allowed if _risk(registry, n) is Risk.WRITE}
        if writers & set(names):
            raise ConfigurationError(
                f"Tool(s) {sorted(writers & set(names))} change the repo (write risk). "
                "Set QAP_MCP_ALLOW_WRITE=true to expose them. The approval gate lives in the "
                "agent, so an MCP host must then provide its own approval step."
            )
        allowed -= writers
    if read_only:
        allowed = {n for n in allowed if _risk(registry, n) is Risk.READ}
    return allowed


def create_server(
    registry: ToolRegistry, allowed: set[str] | None = None, max_concurrent: int = 2
) -> Server:
    server: Server = Server("qa-platform", instructions=INSTRUCTIONS)
    gate = asyncio.Semaphore(max_concurrent)  # caps simultaneous test runs

    @server.list_tools()
    async def _list_tools() -> list[types.Tool]:
        tools = []
        for spec in registry.specs(allowed):
            read_only = spec.risk is Risk.READ
            tools.append(
                types.Tool(
                    name=spec.name,
                    description=spec.description,
                    inputSchema=spec.input_schema(),
                    annotations=types.ToolAnnotations(
                        readOnlyHint=read_only,
                        destructiveHint=False if read_only else spec.risk is Risk.WRITE,
                        idempotentHint=read_only,
                        openWorldHint=False,
                    ),
                )
            )
        return tools

    @server.call_tool()
    async def _call_tool(name: str, arguments: dict | None) -> list[types.TextContent]:
        spec = registry.get(name)
        gated = (
            spec is not None and spec.risk is not Risk.READ and (allowed is None or name in allowed)
        )
        if gated:
            async with gate:
                result = await asyncio.to_thread(registry.call, name, arguments or {}, allowed)
        else:
            result = await asyncio.to_thread(registry.call, name, arguments or {}, allowed)
        text = result.to_json(registry.max_output_chars)
        if not result.ok:
            raise ToolCallFailed(text)
        return [types.TextContent(type="text", text=text)]

    return server


async def serve_stdio(registry: ToolRegistry, allowed: set[str], max_concurrent: int) -> None:
    server = create_server(registry, allowed, max_concurrent)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main() -> int:
    configure_logging()
    s = get_settings()
    try:
        init_db()
        registry = get_registry()
        names = [n.strip() for n in s.mcp_tools.split(",") if n.strip()]
        allowed = resolve_allowed(registry, names, s.mcp_read_only, s.mcp_allow_write)
    except QAPlatformError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    log.info("mcp_server_starting", tools=sorted(allowed), read_only=s.mcp_read_only)
    asyncio.run(serve_stdio(registry, allowed, s.mcp_max_concurrent_runs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
