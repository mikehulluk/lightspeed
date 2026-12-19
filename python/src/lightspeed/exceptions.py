class LightspeedError(Exception):
    """Base of the errors lightspeed defines. A wrong argument (a column
    that is not there or not drawn, a type, a bucket count) raises
    ValueError or TypeError, and seriessource's errors (`ss.Error`) pass
    through as they are."""


class InvalidSeriesError(LightspeedError):
    """Raised when a series or piece is internally inconsistent."""


class NonMonotonicXError(InvalidSeriesError):
    """Raised when an irregular x array is not sorted, which the cache relies on."""


class CacheCorruptError(LightspeedError):
    """A pyramid file is not one this lightspeed reads: it is built again."""
