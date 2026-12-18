"""Fast, zoomable plots of very large recordings.

A recording is described by a seriessource `RecordingSpec`. Each part of a
column is reduced once into a min/max level-of-detail pyramid, cached in an
HDF5 file named by what the data is, and queried at the resolution the view
needs.

The core - building and querying pyramids, and `RecordingView`, which says
what to draw for a view - needs no plotting library, and is what any
plotting tool builds on. Drawing with matplotlib is `lightspeed.mpl`, which
needs the `mpl` extra (`pip install "lightspeed-series[mpl]"`); its
`plot_series` (the one call from a spec to a zoomable plot), `SeriesPlot`
and `plot_pieces` can also be named from here, and matplotlib is imported
only when one of them is. `axis_x` gives a part's rows' x as plots place
them, for anything drawn beside a series.
"""

from typing import Any

from .axis import axis_kind, axis_x
from .cache import cache_limit
from .cachedir import resolve_cache_dir
from .constants import PLOT_SERIES_HOOK
from .exceptions import InvalidSeriesError, LightspeedError, NonMonotonicXError
from .pieces import PiecewiseView, SeriesPiece, pyramid_in_memory
from .recording import RecordingView, pyramid_keys
from .view import Frame, MissingStyle

__all__ = [
    "Frame",
    "InvalidSeriesError",
    "LightspeedError",
    "MissingStyle",
    "NonMonotonicXError",
    "PLOT_SERIES_HOOK",
    "PiecewiseView",
    "RecordingView",
    "SeriesPiece",
    "axis_kind",
    "axis_x",
    "cache_limit",
    "pyramid_in_memory",
    "pyramid_keys",
    "resolve_cache_dir",
]

# Named here for convenience, but defined in lightspeed.mpl, which imports
# matplotlib; loading them on first use keeps `import lightspeed` free of it.
_MPL_NAMES = ("SeriesPlot", "plot_pieces", "plot_series")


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
