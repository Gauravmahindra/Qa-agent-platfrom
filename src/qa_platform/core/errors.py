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


class ChangeRejectedError(ExecutionError):
    """A proposed change was refused. Carries what an agent needs to react."""

    def __init__(
        self, code: str, message: str, retryable: bool = False, hint: str | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.hint = hint


class EvaluationError(QAPlatformError):
    """An evaluation dataset or configuration is invalid."""


class LearningError(QAPlatformError):
    """A learning-loop request was invalid, unsafe or not yet allowed."""
