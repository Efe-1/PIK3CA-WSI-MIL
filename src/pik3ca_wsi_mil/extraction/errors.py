"""Common exception types for WSI Research."""


class WSIResearchError(Exception):
    """Base class for expected application errors."""


class ConfigurationError(WSIResearchError):
    """Raised when application configuration is invalid."""


class ProjectError(WSIResearchError):
    """Raised when a research project cannot be opened or managed."""


class DataValidationError(WSIResearchError):
    """Raised when input data fails validation."""


class MissingResolutionError(DataValidationError):
    """Raised when a slide has no physical resolution (MPP), so it cannot be cut at a fixed magnification.
    Permanent: downloading the slide again does not help."""


class DependencyError(WSIResearchError):
    """Raised when a required dependency is unavailable."""


class OperationCancelledError(WSIResearchError):
    """Raised when an operation is cancelled."""


class TestSetAccessError(WSIResearchError):
    """Raised when locked test data is requested without an explicit unlock."""

    __test__ = False  # not a pytest test class despite the name


class TestSetLockError(WSIResearchError):
    """Raised when a locked test partition no longer matches its lock."""

    __test__ = False
