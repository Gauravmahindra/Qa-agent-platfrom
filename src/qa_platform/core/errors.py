"""Project exceptions. Catch these at API/CLI boundaries and show a clean message."""


class QAPlatformError(Exception):
    """Base class for all expected platform errors."""


class ConfigurationError(QAPlatformError):
    """Missing or invalid configuration."""


class ExecutionError(QAPlatformError):
    """A test run could not be set up or executed as requested."""
