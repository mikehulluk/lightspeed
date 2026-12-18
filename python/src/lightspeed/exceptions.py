class LightspeedError(Exception):
    """Base error for every error lightspeed raises."""


class InvalidSeriesError(LightspeedError):
    """Raised when a series or piece is internally inconsistent."""


class NonMonotonicXError(InvalidSeriesError):
    """Raised when an irregular x array is not sorted, which the cache relies on."""


class CacheCorruptError(LightspeedError):
    """A pyramid file is not one this lightspeed reads: it is built again."""
