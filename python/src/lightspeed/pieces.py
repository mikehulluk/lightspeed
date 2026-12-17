"""Plots made of pieces: parts of one or more series, each placed on the axis by itself.

A recording with gaps, the parts of a long series within some windows, or
several recordings laid from a common zero are all drawn from the rows of a
few arrays. A `SeriesPiece` is one run of rows and where it goes on the x
axis. Pieces of the same array share its pyramid, so cutting a series up or
moving it along the axis builds nothing. A `PiecewiseView` follows all the
pieces of a plot together and gives one `Frame` for them, with a gap between
each piece and the next, so they are drawn as one line or band however many
there are::

    handle = build_or_get_cache(spec)
    source = spec.open_y()
    view = PiecewiseView([
        SeriesPiece(handle, source, rows=(0, 5000), x0=0.0, dx=0.001),
        SeriesPiece(handle, source, rows=(90000, 95000), x0=60.0, dx=0.001),
    ])
    frame = view.frame(0.0, 70.0, width_px=800)

`pyramid_in_memory` gives the same for an array that is not in a file.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from .arraysource import ArraySource
from .cache import CacheHandle
from .constants import DEFAULT_CHUNK_SIZE, HASH_STREAM_BLOCK, MIN_LEVEL_BUCKETS, MINMAX_DTYPE, aligned_stream_block, is_power_of_two
from .exceptions import InvalidSourceSpecError
from .pyramid import LevelArrays, LevelZeroBuilder, cascade_levels
from .query import QueryResult, query_range, summarise_rows
from .status import MASK_DTYPE
from .timing import TimingProbeLike
from .view import DEFAULT_TARGET_BUCKETS, Frame, indicator_label


class MemoryArraySource:
    """An `ArraySource` for an array held in memory."""

    def __init__(self, values: np.ndarray) -> None:
        self.values = np.asarray(values)
        if self.values.ndim != 1:
            raise ValueError(f"expected a 1-D array, got {self.values.ndim}-D")

    @property
    def length(self) -> int:
        return self.values.shape[0]

    @property
    def dtype(self) -> np.dtype:
        return self.values.dtype

    def read_range(self, start: int, end: int) -> np.ndarray:
        return self.values[start:end]

    def iter_blocks(self, block_size: int):
        for offset in range(0, self.length, block_size):
            yield self.read_range(offset, offset + block_size)

    def close(self) -> None:
        pass


@dataclass(frozen=True)
class MemoryPyramid:
    """What `CacheHandle` offers a query, for a pyramid that is not in a file."""

    source_length: int
    chunk_size: int
    levels: list[LevelArrays] = field(repr=False)
    irregular_x: bool = False

    @property
    def n_levels(self) -> int:
        return len(self.levels)

    def level_group(self, level: int) -> dict[str, np.ndarray]:
        arrays = self.levels[level]
        # Copies, as reading a file gives, since a query may change what it was given.
        return {"y_min": arrays.y_min.copy(), "y_max": arrays.y_max.copy(), "missing": arrays.missing.copy()}


def pyramid_in_memory(values: np.ndarray, *, chunk_size: int = DEFAULT_CHUNK_SIZE) -> tuple[MemoryPyramid, MemoryArraySource]:
    """The (handle, source) of an array held in memory, for a `SeriesPiece`. Writes no file."""
    if not is_power_of_two(chunk_size):
        raise InvalidSourceSpecError(f"chunk_size must be a power of two, got {chunk_size}")
    source = MemoryArraySource(values)
    builder = LevelZeroBuilder(chunk_size, irregular_x=False)
    for block in source.iter_blocks(aligned_stream_block(HASH_STREAM_BLOCK, chunk_size)):
        builder.feed(block)
    levels = cascade_levels(builder.finish(), MIN_LEVEL_BUCKETS)
    return MemoryPyramid(source.length, chunk_size, levels), source


@dataclass(frozen=True, eq=False)
class SeriesPiece:
    """One run of rows of an array, and where its samples go on the x axis.

    `rows` is the first row and the one after the last. Sample `k` of the
    piece goes at `x0 + k * dx`, or at `x[k]` if `x` is given, which must be
    strictly increasing. `handle` is the pyramid of the whole array, built for a uniform
    grid, and `source` reads the array itself when a view is zoomed in. The
    source is left open. Missing samples are the NaNs: a status array is not
    used here.
    """

    handle: CacheHandle | MemoryPyramid
    source: ArraySource
    rows: tuple[int, int]
    x0: float = 0.0
    dx: float = 1.0
    x: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        start, stop = self.rows
        if not 0 <= start < stop <= self.handle.source_length:
            raise InvalidSourceSpecError(f"rows {start} to {stop} are not within the {self.handle.source_length} samples")
        if self.source.length != self.handle.source_length:
            raise InvalidSourceSpecError(
                f"the source has {self.source.length} samples but its pyramid has {self.handle.source_length}"
            )
        if self.handle.irregular_x:
            raise InvalidSourceSpecError("a piece needs a pyramid built without an x dataset; give the piece its x")
        if self.x is None:
            if not self.dx > 0:
                raise InvalidSourceSpecError(f"dx must be positive, got {self.dx}")
        elif len(self.x) != stop - start:
            raise InvalidSourceSpecError(f"a piece of {stop - start} rows was given {len(self.x)} x values")

    def x_range(self) -> tuple[float, float]:
        if self.x is not None:
            return float(self.x[0]), float(self.x[-1])
        return self.x0, self.x0 + (self.rows[1] - self.rows[0] - 1) * self.dx

    # What query_range asks of a SourceSpec. A coordinate is a row of the array.

    def open_y(self) -> ArraySource:
        return _KeptOpen(self.source)

    def open_x(self) -> None:
        return None

    def open_status(self) -> None:
        return None

    def x_of_coord(self, coord: np.ndarray | float) -> np.ndarray | float:
        position = np.asarray(coord, dtype=np.float64) - self.rows[0]
        if self.x is None:
            return self.x0 + position * self.dx
        # A bucket's centre can fall between two samples.
        position = np.clip(position, 0, len(self.x) - 1)
        before = np.floor(position).astype(np.intp)
        after = np.minimum(before + 1, len(self.x) - 1)
        return self.x[before] + (position - before) * (self.x[after] - self.x[before])

    def coord_of_x(self, x: float) -> float:
        if self.x is None:
            return self.rows[0] + (x - self.x0) / self.dx
        after = int(np.searchsorted(self.x, x, side="left"))
        if after < len(self.x) and self.x[after] == x:
            return self.rows[0] + after
        # Between two samples: query_range rounds outwards, to take in both.
        return self.rows[0] + after - 0.5


class _KeptOpen:
    """A source that outlives the query reading it."""

    def __init__(self, source: ArraySource) -> None:
        self.read_range = source.read_range

    def close(self) -> None:
        pass


@dataclass
class PiecewiseView:
    """Several pieces, followed together through the views a plot shows of them.

    The counterpart of `SeriesView`: call `frame` whenever the plot's x range
    or width changes. Pieces are drawn in the order given. A piece too narrow
    for a bucket of its own is widened to one, so that it can be seen.
    """

    pieces: Sequence[SeriesPiece]
    target_buckets: int | None = None
    timing: TimingProbeLike | None = None

    _drawn: tuple[float, float, int] | None = field(default=None, init=False, repr=False)
    # The whole of each piece as one bucket, kept once it has been needed.
    _summaries: dict[int, QueryResult] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.pieces:
            raise InvalidSourceSpecError("a plot needs at least one piece")
        ranges = np.array([piece.x_range() for piece in self.pieces], dtype=np.float64)
        self._starts, self._ends = ranges[:, 0], ranges[:, 1]

    def full_x_range(self) -> tuple[float, float]:
        return float(self._starts.min()), float(self._ends.max())

    def buckets_for(self, width_px: float | None) -> int:
        buckets = max(1, int(width_px)) if width_px and width_px > 1 else DEFAULT_TARGET_BUCKETS
        return buckets if self.target_buckets is None else min(buckets, max(1, self.target_buckets))

    def frame(self, x_start: float, x_end: float, width_px: float | None = None, *, force: bool = False) -> Frame | None:
        """What to draw from `x_start` to `x_end`, or None if that was drawn last (unless `force`)."""
        buckets = self.buckets_for(width_px)
        drawn = (x_start, x_end, buckets)
        if not force and self._drawn == drawn:
            return None
        visible = np.flatnonzero((self._starts <= x_end) & (self._ends >= x_start))
        bucket_width = (x_end - x_start) / buckets
        results = [self._query(int(index), x_start, x_end, bucket_width) for index in visible]
        results = [result for result in results if len(result.x)]
        self._drawn = drawn

        joined = _joined(results, bucket_width)
        points = replace(joined, x=np.concatenate([result.x for result in results])) if results else joined
        return replace(Frame.of(joined), label=indicator_label(points))

    def _query(self, index: int, x_start: float, x_end: float, bucket_width: float) -> QueryResult:
        piece = self.pieces[index]
        start, end = self._starts[index], self._ends[index]
        if start >= x_start and end <= x_end and end - start <= bucket_width:
            if index not in self._summaries:
                self._summaries[index] = _as_one_bucket(piece)
            return self._summaries[index]
        shown = min(end, x_end) - max(start, x_start)
        buckets = max(1, int(np.ceil(shown / bucket_width))) if bucket_width > 0 else 1
        return query_range(piece.handle, piece, x_start, x_end, buckets, rows=piece.rows, timing=self.timing)


def _as_one_bucket(piece: SeriesPiece) -> QueryResult:
    x, low, high, missing = summarise_rows(piece.handle, piece, *piece.rows)
    count = piece.rows[1] - piece.rows[0]
    return QueryResult(
        x=np.array([x]), y_min=np.array([low]), y_max=np.array([high]), missing=np.array([missing], dtype=MASK_DTYPE),
        level=-1, from_cache=False, raw=count == 1, sample_count=count,
    )


def _joined(results: list[QueryResult], bucket_width: float) -> QueryResult:
    """One result for all the pieces, with a NaN between each and the next."""
    raw = bool(results) and all(result.raw for result in results)
    x_parts, low_parts, high_parts, missing_parts = [], [], [], []
    gap = np.array([np.nan])
    for number, result in enumerate(results):
        x, low, high, missing = result.x, result.y_min, result.y_max, result.missing
        if len(x) == 1 and not raw:
            # A single point has no width, so it would not be drawn.
            x = np.array([x[0] - bucket_width / 2, x[0] + bucket_width / 2])
            low, high, missing = np.repeat(low, 2), np.repeat(high, 2), np.repeat(missing, 2)
        if number:
            x_parts.append(x[:1])
            low_parts.append(gap)
            high_parts.append(gap)
            missing_parts.append(np.zeros(1, dtype=MASK_DTYPE))
        x_parts.append(x)
        low_parts.append(low)
        high_parts.append(high)
        missing_parts.append(missing)

    def join(parts: list[np.ndarray], dtype: type) -> np.ndarray:
        return np.concatenate(parts) if parts else np.array([], dtype=dtype)

    return QueryResult(
        x=join(x_parts, np.float64),
        y_min=join(low_parts, MINMAX_DTYPE),
        y_max=join(high_parts, MINMAX_DTYPE),
        level=max((result.level for result in results), default=-1),
        from_cache=any(result.from_cache for result in results),
        raw=raw,
        sample_count=sum(result.sample_count for result in results),
        missing=join(missing_parts, MASK_DTYPE),
    )
