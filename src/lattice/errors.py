class LatticeError(Exception):
    """Base class for all errors Lattice raises on purpose."""

class SourceUnavailable(LatticeError):
    """A Source (e.g. Scopus) cant be used right now"""

    