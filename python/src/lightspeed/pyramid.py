"""Min/max pyramids: building one from a series' rows, and `Pyramid`, which a query reads.

The levels are those of doc/cache-format.md, section 3.3. A `Pyramid` holds
them in memory, but for a level too large to (more than `_IN_MEMORY_BUCKETS`
buckets: a series of about 500 million rows), which is read from the
pyramid's file as needed. At most `_MAX_OPEN_FILES` such files are open at
once, across every pyramid, so a plot of thousands of parts never meets the
system's limit on open files.
"""

from __future__ import annotations

import threading
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np

from .constants import MIN_LEVEL_BUCKETS, MINMAX_DTYPE, STREAM_BLOCK
from .exceptions import InvalidSeriesError, NonMonotonicXError
from .status import MASK_DTYPE

_IN_MEMORY_BUCKETS = 1 << 20
_MAX_OPEN_FILES = 16


# A NaN in the source is a missing sample, not a value: a bucket's envelope is
# the min/max of the samples it does have, and only a bucket with no samples at
# all is NaN (which matplotlib draws as a gap). numpy's plain min/max would
# instead make the whole bucket NaN, and then every level above it, so one bad
# reading in a chunk of 4096 blanked the chunk at every zoom. nanmin/nanmax warn
# on an all-NaN slice; that case is the intended result here, so the warning is
# silenced rather than the caller having to.
def _nan_min(values: np.ndarray, axis: int | None = None) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmin(values, axis=axis)


def _nan_max(values: np.ndarray, axis: int | None = None) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmax(values, axis=axis)


@dataclass(frozen=True)
class LevelArrays:
    """One pyramid level's bucket data. x_min/x_max are None for uniform-grid series."""

    y_min: np.ndarray
    y_max: np.ndarray
    x_min: np.ndarray | None
    x_max: np.ndarray | None
    # Per bucket, which kinds of missing sample it holds: bit k for kind k (see status.py).
    missing: np.ndarray


def reduce_bits_to_buckets(bits: np.ndarray, chunk_size: int) -> np.ndarray:
    """OR of the per-sample missing bits over each chunk_size-wide bucket (a short last one included)."""
    length = bits.shape[0]
    n_full = length // chunk_size
    parts = []
    if n_full > 0:
        parts.append(np.bitwise_or.reduce(bits[: n_full * chunk_size].reshape(n_full, chunk_size), axis=1))
    if length > n_full * chunk_size:
        parts.append(np.array([np.bitwise_or.reduce(bits[n_full * chunk_size :])], dtype=MASK_DTYPE))
    if not parts:
        return np.array([], dtype=MASK_DTYPE)
    return np.concatenate(parts).astype(MASK_DTYPE, copy=False)


def reduce_block_to_buckets(
    y_block: np.ndarray,
    x_block: np.ndarray | None,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vectorized min/max reduction of a 1-D block into chunk_size-wide buckets.

    The block need not be an exact multiple of chunk_size; any trailing
    remainder becomes one final, shorter bucket.
    """
    length = y_block.shape[0]
    n_full = length // chunk_size
    remainder = length - n_full * chunk_size

    y_min_parts = []
    y_max_parts = []
    x_min_parts: list[np.ndarray] = []
    x_max_parts: list[np.ndarray] = []

    if n_full > 0:
        full_len = n_full * chunk_size
        y_full = y_block[:full_len].reshape(n_full, chunk_size)
        y_min_parts.append(_nan_min(y_full, axis=1))
        y_max_parts.append(_nan_max(y_full, axis=1))
        if x_block is not None:
            x_full = x_block[:full_len].reshape(n_full, chunk_size)
            x_min_parts.append(x_full.min(axis=1))
            x_max_parts.append(x_full.max(axis=1))

    if remainder > 0:
        y_tail = y_block[n_full * chunk_size :]
        y_min_parts.append(np.array([_nan_min(y_tail)], dtype=MINMAX_DTYPE))
        y_max_parts.append(np.array([_nan_max(y_tail)], dtype=MINMAX_DTYPE))
        if x_block is not None:
            x_tail = x_block[n_full * chunk_size :]
            x_min_parts.append(np.array([x_tail.min()], dtype=x_block.dtype))
            x_max_parts.append(np.array([x_tail.max()], dtype=x_block.dtype))

    y_min = np.concatenate(y_min_parts).astype(MINMAX_DTYPE, copy=False)
    y_max = np.concatenate(y_max_parts).astype(MINMAX_DTYPE, copy=False)
    x_min = np.concatenate(x_min_parts) if x_block is not None else None
    x_max = np.concatenate(x_max_parts) if x_block is not None else None
    return y_min, y_max, x_min, x_max


class LevelZeroBuilder:
    """Consumes raw (y[, x]) blocks in order, accumulates chunk_size buckets."""

    def __init__(self, chunk_size: int, irregular_x: bool) -> None:
        self.chunk_size = chunk_size
        self.irregular_x = irregular_x
        self._y_min_parts: list[np.ndarray] = []
        self._y_max_parts: list[np.ndarray] = []
        self._x_min_parts: list[np.ndarray] = []
        self._x_max_parts: list[np.ndarray] = []
        self._missing_parts: list[np.ndarray] = []
        self._carry_y: np.ndarray | None = None
        self._carry_x: np.ndarray | None = None
        self._carry_bits: np.ndarray | None = None
        self._total_samples = 0

    def feed(self, y_block: np.ndarray, x_block: np.ndarray | None, bits: np.ndarray) -> None:
        """Take the next samples, their coordinates (irregular) and their missing-kind bits."""
        self._total_samples += y_block.shape[0]

        if self._carry_y is not None:
            y_block = np.concatenate([self._carry_y, y_block])
            bits = np.concatenate([self._carry_bits, bits])
            if x_block is not None:
                x_block = np.concatenate([self._carry_x, x_block])

        length = y_block.shape[0]
        n_full = length // self.chunk_size
        full_len = n_full * self.chunk_size

        if full_len > 0:
            y_min, y_max, x_min, x_max = reduce_block_to_buckets(
                y_block[:full_len],
                x_block[:full_len] if x_block is not None else None,
                self.chunk_size,
            )
            self._y_min_parts.append(y_min)
            self._y_max_parts.append(y_max)
            self._missing_parts.append(reduce_bits_to_buckets(bits[:full_len], self.chunk_size))
            if x_min is not None:
                self._x_min_parts.append(x_min)
                self._x_max_parts.append(x_max)

        if full_len < length:
            self._carry_y = y_block[full_len:]
            self._carry_x = x_block[full_len:] if x_block is not None else None
            self._carry_bits = bits[full_len:]
        else:
            self._carry_y = None
            self._carry_x = None
            self._carry_bits = None

    def finish(self) -> LevelArrays:
        if self._carry_y is not None and self._carry_y.shape[0] > 0:
            y_min, y_max, x_min, x_max = reduce_block_to_buckets(
                self._carry_y, self._carry_x, self.chunk_size
            )
            self._y_min_parts.append(y_min)
            self._y_max_parts.append(y_max)
            self._missing_parts.append(reduce_bits_to_buckets(self._carry_bits, self.chunk_size))
            if x_min is not None:
                self._x_min_parts.append(x_min)
                self._x_max_parts.append(x_max)
            self._carry_y = None
            self._carry_x = None
            self._carry_bits = None

        y_min = np.concatenate(self._y_min_parts) if self._y_min_parts else np.array([], dtype=MINMAX_DTYPE)
        y_max = np.concatenate(self._y_max_parts) if self._y_max_parts else np.array([], dtype=MINMAX_DTYPE)
        x_min = np.concatenate(self._x_min_parts) if self.irregular_x and self._x_min_parts else None
        x_max = np.concatenate(self._x_max_parts) if self.irregular_x and self._x_max_parts else None
        missing = np.concatenate(self._missing_parts) if self._missing_parts else np.array([], dtype=MASK_DTYPE)
        return LevelArrays(y_min=y_min, y_max=y_max, x_min=x_min, x_max=x_max, missing=missing)


def cascade_levels(level0: LevelArrays, min_level_buckets: int) -> list[LevelArrays]:
    """Build the full pyramid from level0 by pairwise-combining adjacent buckets."""
    levels = [level0]
    current = level0

    while len(current.y_min) > 1 and len(current.y_min) > min_level_buckets:
        n = len(current.y_min)
        n_pairs = n // 2
        has_remainder = n % 2 == 1
        paired_len = 2 * n_pairs

        y_min = np.fmin(current.y_min[0:paired_len:2], current.y_min[1:paired_len:2])
        y_max = np.fmax(current.y_max[0:paired_len:2], current.y_max[1:paired_len:2])
        if has_remainder:
            y_min = np.concatenate([y_min, current.y_min[-1:]])
            y_max = np.concatenate([y_max, current.y_max[-1:]])

        x_min = x_max = None
        if current.x_min is not None:
            x_min = np.minimum(current.x_min[0:paired_len:2], current.x_min[1:paired_len:2])
            x_max = np.maximum(current.x_max[0:paired_len:2], current.x_max[1:paired_len:2])
            if has_remainder:
                x_min = np.concatenate([x_min, current.x_min[-1:]])
                x_max = np.concatenate([x_max, current.x_max[-1:]])

        missing = np.bitwise_or(current.missing[0:paired_len:2], current.missing[1:paired_len:2])
        if has_remainder:
            missing = np.concatenate([missing, current.missing[-1:]])

        current = LevelArrays(y_min=y_min, y_max=y_max, x_min=x_min, x_max=x_max, missing=missing)
        levels.append(current)

    return levels


# What a build reads: rows `start` to `stop` as (values as float64, NaN where
# not valid; coordinates, or None for a uniform series; missing-kind bits).
Rows = Callable[[int, int], tuple[np.ndarray, "np.ndarray | None", np.ndarray]]


def build_levels(read: Rows, length: int, chunk_size: int, *, irregular: bool, where: str = "",
                 progress: Callable[[int], None] | None = None) -> list[LevelArrays]:
    """Every level of the pyramid of `length` rows, read a block at a time.
    `progress(rows)` is told the rows of each block as it is reduced."""
    builder = LevelZeroBuilder(chunk_size, irregular)
    last_x = None
    for start in range(0, length, STREAM_BLOCK):
        stop = min(start + STREAM_BLOCK, length)
        values, x, bits = read(start, stop)
        if len(values) != stop - start:
            raise InvalidSeriesError(f"{where}: rows {start} to {stop} gave {len(values)} values")
        if irregular:
            _require_non_decreasing(x, last_x, start, where)
            last_x = x[-1]
        builder.feed(values, x, bits)
        if progress is not None:
            progress(stop - start)
    return cascade_levels(builder.finish(), MIN_LEVEL_BUCKETS)


def _require_non_decreasing(x: np.ndarray, before: Any, offset: int, where: str) -> None:
    """NonMonotonicXError at the first coordinate less than the one before it."""
    if before is not None and x[0] < before:
        bad = offset
    else:
        steps = np.flatnonzero(x[1:] < x[:-1])
        if not steps.size:
            return
        bad = offset + int(steps[0]) + 1
    raise NonMonotonicXError(f"{where}: row {bad}'s x is less than the row before it's; "
                             "lightspeed draws x that does not decrease")


_NAMES = ("y_min", "y_max", "missing", "x_min", "x_max")
# How a file holds a pyramid (doc/cache-format.md, section 3.2): every
# level's buckets in one dataset, level after level, and for an irregular
# series their x in another, so opening a small pyramid is one read or two.
BUCKET_DTYPE = np.dtype([("y_min", "<f8"), ("y_max", "<f8"), ("missing", "<u4")])


def x_dtype_of(x_dtype: np.dtype) -> np.dtype:
    return np.dtype([("x_min", x_dtype), ("x_max", x_dtype)])


class Pyramid:
    """The min/max levels of one series of `source_length` rows, level 0
    with one bucket per `chunk_size` rows. Read with `read`; a level kept in
    its file (`path`) is read from it, other levels are in memory."""

    def __init__(self, levels: list[dict[str, np.ndarray | None]], source_length: int, chunk_size: int,
                 path: Path | None = None) -> None:
        self._levels = levels
        self.source_length = source_length
        self.chunk_size = chunk_size
        self.path = path
        self.irregular_x = "x_min" in levels[0]
        self.n_levels = len(levels)
        self._level0_x: tuple[np.ndarray, np.ndarray] | None = None
        self._starts = np.zeros(len(levels) + 1, dtype=np.int64)  # where each level is in the file
        self._starts[1:] = np.cumsum([_count(level) for level in levels])

    @classmethod
    def of(cls, levels: list[LevelArrays], source_length: int, chunk_size: int, path: Path | None = None) -> "Pyramid":
        """A pyramid of levels just built: with `path` (where they were
        written), a level too large to keep is left there."""
        kept = []
        for number, level in enumerate(levels):
            arrays = {name: getattr(level, name) for name in _NAMES if getattr(level, name) is not None}
            if path is not None and len(level.y_min) > _IN_MEMORY_BUCKETS:
                arrays = {name: (array if number == 0 and name.startswith("x_") else _OnDisk(len(level.y_min)))
                          for name, array in arrays.items()}
            kept.append(arrays)
        return cls(kept, source_length, chunk_size, path)

    def read(self, level: int, name: str, start: int = 0, stop: int | None = None) -> np.ndarray:
        """Buckets `start` to `stop` of one of a level's arrays (`y_min`,
        `y_max`, `missing`, and `x_min`, `x_max` when irregular). Do not
        change what is returned: it may be the pyramid's own."""
        array = self._levels[level][name]
        if not isinstance(array, _OnDisk):
            return array[start:stop]
        count = array.count
        first = int(self._starts[level])
        start, stop = min(start, count), count if stop is None else min(stop, count)
        dataset = "/x" if name.startswith("x_") else "/buckets"
        return _read_file(self.path, dataset, first + start, first + max(start, stop))[name]

    def level0_x(self) -> tuple[np.ndarray, np.ndarray]:
        """Level 0's (x_min, x_max) as float64, made once: one pair per chunk,
        searched on every pan and zoom of an irregular series."""
        if self._level0_x is None:
            self._level0_x = tuple(np.asarray(self._levels[0][name], dtype=np.float64) for name in ("x_min", "x_max"))
        return self._level0_x

    def close(self) -> None:
        """Closes its file, if a level is read from it."""
        if self.path is not None:
            _close_file(self.path)


@dataclass(frozen=True)
class _OnDisk:
    """A level's array left in the pyramid's file: `count` buckets."""

    count: int


def _count(level: dict[str, Any]) -> int:
    array = level["y_min"]
    return array.count if isinstance(array, _OnDisk) else len(array)


# Files of pyramids with a level read from them, the least recently used first.
_open_files: OrderedDict[Path, h5py.File] = OrderedDict()
_files_lock = threading.Lock()


def _read_file(path: Path, name: str, start: int, stop: int) -> np.ndarray:
    with _files_lock:
        file = _open_files.pop(path, None)
        if file is None:
            file = h5py.File(path, "r")
        _open_files[path] = file
        while len(_open_files) > _MAX_OPEN_FILES:
            _open_files.popitem(last=False)[1].close()
        return file[name][start:stop]


def _close_file(path: Path) -> None:
    with _files_lock:
        file = _open_files.pop(path, None)
        if file is not None:
            file.close()
