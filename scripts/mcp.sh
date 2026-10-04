#!/usr/bin/env bash
# Starts the MCP server regardless of the caller's working directory.
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python -m qa_platform.mcp_server