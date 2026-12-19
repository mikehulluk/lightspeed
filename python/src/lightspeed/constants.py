from __future__ import annotations

import numpy as np

# Rows per level-0 bucket. Private: tests set it smaller.
_CHUNK_SIZE: int = 512
MIN_LEVEL_BUCKETS: int = 8
# 2: level buckets are NaN-aware (a NaN sample no longer blanks its bucket).
# 3: each level stores, per bucket, a mask of the kinds of missing sample it
#    holds (status.py), and a series can have a status array.
# 4: a cache file is named by a key of its arrays' seriessource identities
#    (attribute `key`), not by a hash of their contents; there is no memo.
# 5: the key's `xFrom` holds only what shapes the stored coordinates.
# 6: the key follows the table's x column: a part whose x is a range of
#    moments or numbers stores no x, and its start and step are not in the key.
# 7: the key's statusMap is the map itself, [[code, number], ...], not a
#    fingerprint of it.
SCHEMA_VERSION: int = 7
# Rows read at a time while a pyramid is built.
STREAM_BLOCK: int = 1 << 20
MINMAX_DTYPE = np.float64
# The cache folder's size, past which the pyramids opened least recently are
# removed (lightspeed.cache_limit()).
DEFAULT_CACHE_LIMIT: int = 10_000_000_000

# The method an Axes-like object defines to take over `lightspeed.mpl.plot_series`
# for itself (as numpy's `__array_function__` lets an array type take over numpy
# functions). See `plot_series`.
PLOT_SERIES_HOOK = "__lightspeed_plot_series__"
