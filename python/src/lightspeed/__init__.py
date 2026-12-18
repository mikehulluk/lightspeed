"""Fast, zoomable plots of very large recordings.

A recording is described by a seriessource `RecordingSpec`. Each part of a
column is reduced once into a min/max level-of-detail pyramid, cached in an
HDF5 file named by what the data is, and queried at the resolution the view
needs.

The core - building and querying pyramids, and `RecordingView`, which says
what to draw for a view - needs no plotting library, and is what any
plotting tool builds on. Drawing with matplotlib is `lightspeed.mpl`, which
needs the `mpl` extra (`pip install "lightspeed-series[mpl]"`); its
`plot_series` (the one call from a spec to a zoomable plot), `SeriesPlot`,
`plot_pieces`, `plot_envelope` and `update_envelope_artists` can also be
named from here, and matplotlib is imported only when one of them is.
"""

from typing import Any

from .arraysource import ArraySource
from .cache import CacheHandle, cache_limit
from .cachedir import resolve_cache_dir
from .constants import DEFAULT_CHUNK_SIZE, PLOT_SERIES_HOOK
from .exceptions import (
    CacheCorruptError,
    InvalidSeriesError,
    LightspeedError,
    NonMonotonicXError,
    UnsupportedQueryError,
)
from .pieces import PiecewiseView, SeriesPiece, pyramid_in_memory
from .query import QueryResult, query_range
from .recording import RecordingView, axis_kind, pyramid_keys
from .status import StatusMap
from .view import Frame, MissingStyle

__all__ = [
    "ArraySource",
    "CacheCorruptError",
    "CacheHandle",
    "DEFAULT_CHUNK_SIZE",
    "Frame",
    "InvalidSeriesError",
    "LightspeedError",
    "MissingStyle",
    "NonMonotonicXError",
    "PLOT_SERIES_HOOK",
    "PiecewiseView",
    "QueryResult",
    "RecordingView",
    "SeriesPiece",
    "StatusMap",
    "UnsupportedQueryError",
    "axis_kind",
    "cache_limit",
    "pyramid_in_memory",
    "pyramid_keys",
    "query_range",
    "resolve_cache_dir",
]

# Named here for convenience, but defined in lightspeed.mpl, which imports
# matplotlib; loading them on first use keeps `import lightspeed` free of it.
_MPL_NAMES = ("SeriesPlot", "plot_envelope", "plot_pieces", "plot_series", "update_envelope_artists")


def __getattr__(name: str) -> Any:
    if name in _MPL_NAMES:
        try:
            from . import mpl
        except ModuleNotFoundError as error:
            if error.name is None or not error.name.startswith("matplotlib"):
                raise
            raise ImportError(
                f"lightspeed.{name} draws with matplotlib, which is not installed; "
                'install it with: pip install "lightspeed-series[mpl]"'
            ) from error
        return getattr(mpl, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
