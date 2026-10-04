"""Project exceptions. Catch these at API/CLI boundaries and show a clean message."""


class QAPlatformError(Exception):
    """Base class for all expected platform errors."""


class ConfigurationError(QAPlatformError):
    """Missing or invalid configuration."""


class ExecutionError(QAPlatformError):
    """A test run could not be set up or executed as requested."""


class InvalidRunRequestError(ExecutionError):
    """The run request violated an allowlist. The caller can fix it and retry."""


class AgentError(QAPlatformError):
    """The agent could not do what was asked (for example nothing to resume)."""
