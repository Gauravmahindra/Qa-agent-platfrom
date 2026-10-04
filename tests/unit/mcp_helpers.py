"""Connects an in-memory MCP client to a server, across SDK versions."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import anyio
from mcp import ClientSession


@asynccontextmanager
async def connected_session(server):
    # Newer/older SDKs that ship the one-call helper
    try:
        from mcp.shared.memory import create_connected_server_and_client_session
    except ImportError:
        create_connected_server_and_client_session = None

    if create_connected_server_and_client_session is not None:
        async with create_connected_server_and_client_session(server) as session:
            yield session
        return

    # Fallback: wire the streams ourselves
    from mcp.shared.memory import create_client_server_memory_streams

    async with create_client_server_memory_streams() as (client_streams, server_streams):
        client_read, client_write = client_streams
        server_read, server_write = server_streams
        async with anyio.create_task_group() as tg:
            tg.start_soon(
                lambda: server.run(
                    server_read,
                    server_write,
                    server.create_initialization_options(),
                    raise_exceptions=False,
                )
            )
            async with ClientSession(client_read, client_write) as session:
                await session.initialize()
                yield session
            tg.cancel_scope.cancel()


def with_client(server, action):
    async def runner():
        async with connected_session(server) as session:
            return await action(session)

    return asyncio.run(runner())
