"""python -m qa_platform.mcp_server.demo_client
Starts our server as a subprocess, speaks MCP to it, and prints what happens."""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def _call(session: ClientSession, name: str, args: dict[str, Any]) -> None:
    result = await session.call_tool(name, args)
    text = result.content[0].text if result.content else ""  # type: ignore[union-attr]
    print(f"\n> {name}({args})\n  isError={result.isError}\n  {text[:800]}")


async def run() -> int:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "qa_platform.mcp_server"],
        env=dict(os.environ),
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        listed = await session.list_tools()
        print("Tools offered by the server:")
        for tool in listed.tools:
            summary = (tool.description or "").split("\n")[0]
            print(f"  - {tool.name}: {summary}")
        await _call(session, "search_knowledge", {"query": "TC-LOGIN-004", "top_k": 2})
        await _call(session, "run_tests", {"suite": "nightly"})  # invalid on purpose
        await _call(session, "list_tests", {"target": "ui", "suite": "smoke"})
    return 0


def main() -> int:
    return asyncio.run(run())


if __name__ == "__main__":
    raise SystemExit(main())
