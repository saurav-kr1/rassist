class LatticeError(Exception):
    """Base class for all errors Lattice raises on purpose."""

class SourceUnavailable(LatticeError):
    """A Source (e.g. Scopus) cant be used right now"""

class HTTPFailure(LatticeError):
    """An HTTP request failed."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retry_after: float | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class TransientHTTPError(HTTPFailure):
    """Temporary HTTP failure."""


class PermanentHTTPError(HTTPFailure):
    """Permanent HTTP failure."""    