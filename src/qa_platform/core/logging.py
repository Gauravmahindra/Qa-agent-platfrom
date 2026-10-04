"""Structured logging: readable in dev, JSON in CI/prod.

Always writes to STDERR: stdout is the protocol channel of the MCP stdio server.
"""

from __future__ import annotations

import logging
import sys

import structlog

from qa_platform.core.settings import get_settings


def configure_logging() -> None:
    s = get_settings()
    level = getattr(logging, s.log_level.upper(), logging.INFO)
    renderer = (
        structlog.dev.ConsoleRenderer() if s.env == "dev" else structlog.processors.JSONRenderer()
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
    )


def get_logger(name: str):
    return structlog.get_logger(name)
