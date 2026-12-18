"""Plots made of pieces: series, or runs of their rows, each placed on the axis by itself.

A `SeriesPiece` is the rows of an array with a pyramid, and where they go on
the x axis. A recording's column is a piece per part (`RecordingView`);
the parts of a long series within some windows, or several recordings laid
from a common zero, are pieces too. Pieces of the same array share its
pyramid, so cutting a series up or moving it along the axis builds nothing.
A `PiecewiseView` follows all the pieces of a plot together and gives one
`Frame` for them, with a break between each piece and the next unless the
next `joins_previous`, so they are drawn as one line or band however many
there are::

    handle, source = pyramid_in_memory(values)
    view = PiecewiseView([
        SeriesPiece(handle, source, rows=(0, 5000), x0=0.0, dx=0.001),
        SeriesPiece(handle, source, rows=(90000, 95000), x0=60.0, dx=0.001),
    ])
    frame = view.frame(0.0, 70.0, width_px=800)
"""

from __future__ import annotations

import datetime
import functools
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from .arraysource import ArraySource
from .cache import CacheHandle
from .constants import DEFAULT_CHUNK_SIZE, MIN_LEVEL_BUCKETS, MINMAX_DTYPE, STREAM_BLOCK, aligned_stream_block, is_power_of_two
from .exceptions import InvalidSeriesError
from .pyramid import LevelArrays, LevelZeroBuilder, cascade_levels
from .query import QueryResult, query_range, summarise_rows
from .status import MASK_DTYPE, SKIP, StatusMap, kind_bits, masked_values, sample_kinds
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
        raise InvalidSeriesError(f"chunk_size must be a power of two, got {chunk_size}")
    source = MemoryArraySource(values)
    builder = LevelZeroBuilder(chunk_size, irregular_x=False)
    for block in source.iter_blocks(aligned_stream_block(STREAM_BLOCK, chunk_size)):
        builder.feed(block)
    levels = cascade_levels(builder.finish(), MIN_LEVEL_BUCKETS)
    return MemoryPyramid(source.length, chunk_size, levels), source


@dataclass(frozen=True, eq=False)
class SeriesPiece:
    """Rows of an array with a pyramid, and where its samples go on the x axis.

    `handle` is the pyramid of the whole array and `source` reads the array
    itself when a view is zoomed in; `rows` (the first row and the one after
    the last; default all of them) are the rows shown. The sources are left
    open: whoever opened them closes them.

    Where a sample goes on x:

    - over a pyramid built without x, sample `k` of the piece goes at
      `x0 + k * dx`, or at `x[k]` if `x` is given (strictly increasing);
    - over a pyramid built with x (irregular), `x_source` reads each row's
      coordinate, as the pyramid was built from, and a row goes at
      `x0 + coordinate * dx`.

    With `zone` (an IANA name), that place is a local date (days since
    1970-01-01) and is drawn at the UTC moment its day begins there.

    `status` reads each row's status code, and `status_map` says what each
    means; without them a NaN is the only missing sample. `joins_previous`
    draws the piece joined to the piece before it, rather than after a break.
    """

    handle: CacheHandle | MemoryPyramid
    source: ArraySource
    rows: tuple[int, int] | None = None
    x0: float = 0.0
    dx: float = 1.0
    x: np.ndarray | None = field(default=None, repr=False)
    x_source: ArraySource | None = field(default=None, repr=False)
    status: ArraySource | None = field(default=None, repr=False)
    status_map: StatusMap | None = None
    zone: str | None = None
    joins_previous: bool = False

    def __post_init__(self) -> None:
        length = self.handle.source_length
        if self.rows is None:
            object.__setattr__(self, "rows", (0, length))
        start, stop = self.rows
        if not 0 <= start < stop <= length:
            raise InvalidSeriesError(f"rows {start} to {stop} are not within the {length} samples")
        if self.source.length != length:
            raise InvalidSeriesError(f"the source has {self.source.length} samples but its pyramid has {length}")
        if self.handle.irregular_x:
            if self.x_source is None or self.x is not None:
                raise InvalidSeriesError("a pyramid built with x needs the piece's x_source, which it was built from")
        elif self.x_source is not None:
            raise InvalidSeriesError("a piece with an x_source needs a pyramid built with x")
        if self.x is not None and len(self.x) != stop - start:
            raise InvalidSeriesError(f"a piece of {stop - start} rows was given {len(self.x)} x values")
        if self.x is None and not self.dx > 0:
            raise InvalidSeriesError(f"dx must be positive, got {self.dx}")
        if (self.status is None) != (self.status_map is None):
            raise InvalidSeriesError("a status source and a status map come together")
        if self.status is not None and self.status.length != length:
            raise InvalidSeriesError(f"the status has {self.status.length} samples but its pyramid has {length}")

    @property
    def whole(self) -> bool:
        """Whether the piece is every row of its pyramid."""
        return self.rows == (0, self.handle.source_length)

    # -- what a query reads (query.Placement)

    def read_samples(self, start: int, stop: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(values as float64, NaN where not valid; missing-kind bits; not skipped) of some rows."""
        y = self.source.read_range(start, stop)
        status = self.status.read_range(start, stop) if self.status is not None else None
        kinds = sample_kinds(y, status, self.status_map)
        return masked_values(y, kinds), kind_bits(kinds), kinds != SKIP

    def read_coords(self, start: int, stop: int) -> np.ndarray | None:
        """The rows' coordinates, over a pyramid built with x; else None."""
        return None if self.x_source is None else np.asarray(self.x_source.read_range(start, stop))

    def x_of_coord(self, coord: Any) -> Any:
        """Where on the axis a coordinate (with x) or a row (without) goes."""
        if self.x is not None:
            # A bucket's centre can fall between two samples.
            position = np.clip(np.asarray(coord, dtype=np.float64) - self.rows[0], 0, len(self.x) - 1)
            before = np.floor(position).astype(np.intp)
            after = np.minimum(before + 1, len(self.x) - 1)
            return self.x[before] + (position - before) * (self.x[after] - self.x[before])
        place = np.asarray(coord, dtype=np.float64)
        if self.x_source is None:
            place = place - self.rows[0]
        place = self.x0 + place * self.dx
        return _local_days_to_utc(place, self.zone) if self.zone is not None else place

    def coord_of_x(self, x: float) -> float:
        """The coordinate (with x) or row (without) at axis place `x`."""
        if self.x is not None:
            after = int(np.searchsorted(self.x, x, side="left"))
            if after < len(self.x) and self.x[after] == x:
                return self.rows[0] + after
            # Between two samples: query_range rounds outwards, to take in both.
            return self.rows[0] + after - 0.5
        if self.zone is not None:
            x = _utc_to_local_days(x, self.zone)
        place = (x - self.x0) / self.dx
        return place if self.x_source is not None else self.rows[0] + place

    # -- the whole piece

    def x_range(self) -> tuple[float, float]:
        """Where its first and last samples go on x."""
        return self._x_range

    @functools.cached_property
    def _x_range(self) -> tuple[float, float]:
        start, stop = self.rows
        if self.x is not None:
            return float(self.x[0]), float(self.x[-1])
        if self.x_source is None:
            return float(self.x_of_coord(start)), float(self.x_of_coord(stop - 1))
        if self.whole:
            top = self.handle.level_group(self.handle.n_levels - 1)
            first, last = float(np.asarray(top["x_min"])[0]), float(np.asarray(top["x_max"])[-1])
        else:
            first, last = float(self.read_coords(start, start + 1)[0]), float(self.read_coords(stop - 1, stop)[0])
        return float(self.x_of_coord(first)), float(self.x_of_coord(last))

    def summary(self) -> QueryResult:
        """The piece as one bucket. A whole piece is summarised from its
        pyramid's top level, reading no sample; part of one, from level 0 and
        at most two chunks of samples."""
        count = self.rows[1] - self.rows[0]
        lo, hi = self.x_range()
        if self.whole:
            top = self.handle.level_group(self.handle.n_levels - 1)
            low = float(np.fmin.reduce(np.asarray(top["y_min"])))
            high = float(np.fmax.reduce(np.asarray(top["y_max"])))
            missing = int(np.bitwise_or.reduce(np.asarray(top["missing"])))
        else:
            _, low, high, missing, _, _ = summarise_rows(self.handle, self, *self.rows)
        if np.isnan(low) and missing == 0:  # nothing but skipped samples
            empty = np.array([], dtype=MINMAX_DTYPE)
            return QueryResult(x=empty, y_min=empty, y_max=empty, level=-1, from_cache=True,
                               missing=np.array([], dtype=MASK_DTYPE), x_lo=empty, x_hi=empty, sample_count=count)
        return QueryResult(
            x=np.array([(lo + hi) / 2]), y_min=np.array([low]), y_max=np.array([high]),
            missing=np.array([missing], dtype=MASK_DTYPE), x_lo=np.array([lo]), x_hi=np.array([hi]),
            level=-1, from_cache=self.whole, raw=count == 1, sample_count=count,
        )


@functools.lru_cache(maxsize=None)
def _zone(name: str) -> Any:
    import zoneinfo

    return zoneinfo.ZoneInfo(name)


_EPOCH = datetime.datetime(1970, 1, 1)


def _local_days_to_utc(days: np.ndarray, zone: str) -> Any:
    """Local dates (days since 1970) as the UTC moments their days begin, in days."""
    days = np.asarray(days, dtype=np.float64)
    flat = np.atleast_1d(days)
    whole = np.floor(flat)
    out = flat.copy()
    finite = np.isfinite(whole)
    if finite.any():
        unique, inverse = np.unique(whole[finite], return_inverse=True)
        tz = _zone(zone)
        offsets = np.array([(_EPOCH + datetime.timedelta(days=float(day))).replace(tzinfo=tz).utcoffset()
                            .total_seconds() for day in unique])
        out[finite] = flat[finite] - offsets[inverse] / 86400.0
    return out.reshape(days.shape) if days.ndim else float(out[0])


def _utc_to_local_days(x: float, zone: str) -> float:
    """The inverse: a UTC moment in days as a local date in days."""
    try:
        moment = datetime.datetime.fromtimestamp(x * 86400.0, tz=_zone(zone))
    except (OverflowError, OSError, ValueError):
        return x
    return x + moment.utcoffset().total_seconds() / 86400.0


@dataclass
class PiecewiseView:
    """Several pieces, followed together through the views a plot shows of them.

    Call `frame` whenever the plot's x range or width changes. Pieces are
    drawn in the order given, with a break between each and the next unless
    the next `joins_previous`; with `gap_over` (in x units), also between
    neighbouring points further apart than it. A piece too narrow for a
    bucket of its own is widened to one, so that it can be seen.
    """

    pieces: Sequence[SeriesPiece]
    target_buckets: int | None = None
    timing: TimingProbeLike | None = None
    gap_over: float | None = None

    _drawn: tuple[float, float, int] | None = field(default=None, init=False, repr=False)
    # The whole of each piece as one bucket, kept once it has been needed.
    _summaries: dict[int, QueryResult] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.target_buckets is not None and not (isinstance(self.target_buckets, int) and self.target_buckets >= 1):
            raise ValueError(f"target_buckets is a whole number from 1, not {self.target_buckets!r}")
        ranges = np.array([piece.x_range() for piece in self.pieces], dtype=np.float64).reshape(-1, 2)
        self._starts, self._ends = ranges[:, 0], ranges[:, 1]

    def full_x_range(self) -> tuple[float, float] | None:
        """The x of every piece's samples, first to last; None with no pieces."""
        if not len(self.pieces):
            return None
        return float(self._starts.min()), float(self._ends.max())

    def buckets_for(self, width_px: float | None) -> int:
        """How many buckets a view `width_px` pixels wide needs: one per pixel
        column, `DEFAULT_TARGET_BUCKETS` when the width is not known, and no
        more than `target_buckets`."""
        buckets = max(1, int(width_px)) if width_px and width_px > 1 else DEFAULT_TARGET_BUCKETS
        return buckets if self.target_buckets is None else min(buckets, self.target_buckets)

    def frame(self, x_start: float, x_end: float, width_px: float | None = None, *, force: bool = False) -> Frame | None:
        """What to draw from `x_start` to `x_end`, or None if that was drawn last (unless `force`).
        The two may come in either order (an inverted axis)."""
        x_start, x_end = sorted((x_start, x_end))
        buckets = self.buckets_for(width_px)
        drawn = (x_start, x_end, buckets)
        if not force and self._drawn == drawn:
            return None
        visible = np.flatnonzero((self._starts <= x_end) & (self._ends >= x_start))
        bucket_width = (x_end - x_start) / buckets
        results = [(int(index), self._query(int(index), x_start, x_end, bucket_width)) for index in visible]
        results = [(index, result) for index, result in results if len(result.x)]
        self._drawn = drawn

        joined = _joined(self.pieces, results, bucket_width, self.gap_over)
        points = replace(joined, x=np.concatenate([result.x for _, result in results])) if results else joined
        return replace(Frame.of(joined), label=indicator_label(points))

    def _query(self, index: int, x_start: float, x_end: float, bucket_width: float) -> QueryResult:
        piece = self.pieces[index]
        start, end = self._starts[index], self._ends[index]
        if start >= x_start and end <= x_end and end - start <= bucket_width:
            if index not in self._summaries:
                self._summaries[index] = piece.summary()
            return self._summaries[index]
        shown = min(end, x_end) - max(start, x_start)
        buckets = max(1, int(np.ceil(shown / bucket_width))) if bucket_width > 0 else 1
        return query_range(piece.handle, piece, x_start, x_end, buckets, rows=piece.rows, timing=self.timing)


def _joined(pieces: Sequence[SeriesPiece], results: list[tuple[int, QueryResult]], bucket_width: float,
            gap_over: float | None) -> QueryResult:
    """One result for the pieces shown, with a NaN at each break: between a
    piece and the next unless it joins it, and, with `gap_over`, between
    points whose samples are further apart. Zoomed out, a bucket beside a
    break is drawn across its own samples' extent, so a gap inside a bucket
    widens it rather than being lost."""
    raw = bool(results) and all(result.raw for _, result in results)
    parts: list[tuple[np.ndarray, ...]] = []
    previous = None
    for index, result in results:
        x, low, high, missing = result.x, result.y_min, result.y_max, result.missing
        lo = result.x_lo if result.x_lo is not None else x
        hi = result.x_hi if result.x_hi is not None else x
        if len(x) == 1 and not raw:
            # A single point has no width, so it would not be drawn.
            x = np.array([x[0] - bucket_width / 2, x[0] + bucket_width / 2])
            lo, hi = x, x
            low, high, missing = np.repeat(low, 2), np.repeat(high, 2), np.repeat(missing, 2)
        breaks = np.zeros(len(x), dtype=bool)
        breaks[0] = previous is not None and not (index == previous + 1 and pieces[index].joins_previous)
        parts.append((x, low, high, missing, lo, hi, breaks))
        previous = index

    def join(number: int, dtype: Any) -> np.ndarray:
        return np.concatenate([part[number] for part in parts]).astype(dtype, copy=False) if parts else np.array([], dtype=dtype)

    x, low, high = join(0, np.float64), join(1, MINMAX_DTYPE), join(2, MINMAX_DTYPE)
    missing, lo, hi, breaks = join(3, MASK_DTYPE), join(4, np.float64), join(5, np.float64), join(6, bool)
    if gap_over is not None and len(x) > 1:
        breaks[1:] |= (lo[1:] - hi[:-1]) > gap_over

    if not raw and breaks.any():
        beside = breaks.copy()
        beside[:-1] |= breaks[1:]
        wide = beside & (hi > lo)
        if wide.any():
            rows = np.repeat(np.arange(len(x)), np.where(wide, 2, 1))
            first = np.concatenate([[True], rows[1:] != rows[:-1]])
            x = np.where(wide[rows], np.where(first, lo[rows], hi[rows]), x[rows])
            low, high, missing, lo, hi = low[rows], high[rows], missing[rows], lo[rows], hi[rows]
            breaks = breaks[rows] & first

    at = np.flatnonzero(breaks)
    if at.size:
        x = np.insert(x, at, (hi[at - 1] + lo[at]) / 2)
        low = np.insert(low, at, np.nan)
        high = np.insert(high, at, np.nan)
        missing = np.insert(missing, at, 0)
        lo = np.insert(lo, at, np.nan)
        hi = np.insert(hi, at, np.nan)

    return QueryResult(
        x=x, y_min=low, y_max=high, missing=missing, x_lo=lo, x_hi=hi,
        level=max((result.level for _, result in results), default=-1),
        from_cache=any(result.from_cache for _, result in results),
        raw=raw,
        sample_count=sum(result.sample_count for _, result in results),
    )
