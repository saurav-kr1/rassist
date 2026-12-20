class LatticeError(Exception):
    """Base class for all errors Lattice raises on purpose."""


class SourceUnavailable(LatticeError):
    """A source (e.g. Scopus, Zotero) can't be used right now."""


class HTTPFailure(LatticeError):
    """An HTTP request failed."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class TransientHTTPError(HTTPFailure):
    """Temporary HTTP failure."""


class PermanentHTTPError(HTTPFailure):
    """Permanent HTTP failure."""


class LLMUnavailable(LatticeError):
    """The language model can't be used right now."""


class StructuredOutputError(LatticeError):
    """The language model did not return valid JSON for the requested schema."""


class RAGNotReady(LatticeError):
    """The RAG engine can't run: packages missing or nothing indexed yet."""
