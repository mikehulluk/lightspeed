"""Fast, zoomable plots of very large recordings.

A recording is described by a seriessource `RecordingSpec`. Each part of a
column is reduced once into a min/max level-of-detail pyramid, cached in an
HDF5 file named by what the data is, and queried at the resolution the view
needs.

The core - building and querying pyramids, and `RecordingView`, which says
what to draw for a view - needs no plotting library, and is what any
plotting tool builds on. Drawing with matplotlib is `lightspeed.mpl`
(`import lightspeed.mpl`), which needs the `mpl` extra (`pip install
"lightspeed-series[mpl]"`): `lightspeed.mpl.plot_series` is the one call
from a spec to a zoomable plot. `axis_x` gives a part's rows' x as plots
place them, for anything drawn beside a series; the kind of axis a table
draws on is seriessource's, `ss.axis_kind`.
"""

from .axis import axis_x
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
    "axis_x",
    "cache_limit",
    "pyramid_in_memory",
    "pyramid_keys",
    "resolve_cache_dir",
]

