from __future__ import annotations

import numpy as np

DEFAULT_CHUNK_SIZE: int = 4096
MIN_LEVEL_BUCKETS: int = 8
# 2: level buckets are NaN-aware (a NaN sample no longer blanks its bucket).
# 3: each level stores, per bucket, a mask of the kinds of missing sample it
#    holds (status.py), and a series can have a status array.
# 4: a cache file is named by a key of its arrays' seriessource identities
#    (attribute `key`), not by a hash of their contents; there is no memo.
SCHEMA_VERSION: int = 4
# Rows read at a time while a pyramid is built.
STREAM_BLOCK: int = 1 << 20
MINMAX_DTYPE = np.float64
# The cache folder's size, past which the pyramids opened least recently are
# removed (lightspeed.cache_limit()).
DEFAULT_CACHE_LIMIT: int = 10_000_000_000


def is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def aligned_stream_block(stream_block: int, chunk_size: int) -> int:
    """Round stream_block down to the nearest positive multiple of chunk_size."""
    if stream_block < chunk_size:
        return chunk_size
    return (stream_block // chunk_size) * chunk_size

# The method an Axes-like object defines to take over `lightspeed.plot_series`
# for itself (as numpy's `__array_function__` lets an array type take over numpy
# functions). See `plot_series`.
PLOT_SERIES_HOOK = "__lightspeed_plot_series__"
