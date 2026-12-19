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

    piece = SeriesPiece.in_memory(values, dx=0.001)
    view = PiecewiseView([
        dataclasses.replace(piece, rows=(0, 5000)),
        dataclasses.replace(piece, rows=(90000, 95000), x0=60.0),
    ])
    frame = view.frame(0.0, 70.0, width_px=800)

Samples at uneven x are a pyramid built with x, `SeriesPiece.in_memory(values,
x=x)`, whose pieces read each row's place from its `x_source`.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import constants
from .axis import local_days_to_utc, utc_to_local_days
from .exceptions import InvalidSeriesError
from .pyramid import Pyramid, build_levels
from .query import QueryResult, empty_result, query, summarise_rows
from .status import SKIP, _StatusMap, kind_bits, masked_values, sample_kinds
from .timing import TimingProbeLike
from .view import DEFAULT_MISSING_STYLES, DEFAULT_TARGET_BUCKETS, MISSING_MARK_COLOR, Frame, MissingStyle


class MemoryArraySource:
    """An array held in memory, read as a piece reads its source."""

    def __init__(self, values: np.ndarray) -> None:
        self.values = np.asarray(values)
        if self.values.ndim != 1:
            raise ValueError(f"expected a 1-D array, got {self.values.ndim}-D")
        self.length = self.values.shape[0]
        self.dtype = self.values.dtype

    def read(self, start: int, stop: int) -> np.ndarray:
        return self.values[start:stop]


def read_samples(source: Any, status: Any, status_map: _StatusMap | None, start: int,
                 stop: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(values as float64, NaN where not valid; missing-kind bits; not
    skipped) of some rows: what a build and a query both read."""
    y = source.read(start, stop)
    kinds = sample_kinds(y, status.read(start, stop) if status is not None else None, status_map)
    return masked_values(y, kinds), kind_bits(kinds), kinds != SKIP


def _in_memory(values: np.ndarray, x: np.ndarray | None
               ) -> tuple[Pyramid, MemoryArraySource, MemoryArraySource | None]:
    source = MemoryArraySource(values)
    x_source = None
    if x is not None:
        x_source = MemoryArraySource(x)
        if x_source.length != source.length:
            raise InvalidSeriesError(f"{source.length} values were given {x_source.length} x values")
        if x_source.dtype.kind not in "iuf" or (x_source.dtype.kind == "f" and not np.isfinite(x_source.values).all()):
            raise InvalidSeriesError("x is numbers, with no NaN or infinity")

    def read(start: int, stop: int) -> Any:
        samples, bits, _ = read_samples(source, None, None, start, stop)
        return samples, None if x_source is None else x_source.read(start, stop), bits

    chunk = constants._CHUNK_SIZE
    levels = build_levels(read, source.length, chunk, irregular=x_source is not None, where="SeriesPiece.in_memory")
    return Pyramid.of(levels, source.length, chunk), source, x_source


@dataclass(frozen=True, eq=False)
class SeriesPiece:
    """Rows of an array with a pyramid, and where its samples go on the x axis.

    `pyramid` is that of the whole array, and `source` reads the array
    itself when a view is zoomed in (anything with `length`, `dtype` and
    `read(start, stop)`); `rows` (the first row and the one after the
    last; default all of them) are the rows shown. The sources are left
    open: whoever opened them closes them.

    Where a sample goes on x:

    - over a pyramid built without x, sample `k` of the piece goes at
      `x0 + k * dx`;
    - over a pyramid built with x (irregular), `x_source` reads each row's
      coordinate, as the pyramid was built from, and a row goes at
      `x0 + coordinate * dx`.

    With `zone` (an IANA name), that place is a local date (days since
    1970-01-01) and is drawn at the UTC moment its day begins there. A
    recording's datetime x is stored as int64 nanoseconds since 1970-01-01
    UTC, which a piece places on an axis of days with
    `dx = 1 / 86_400e9`.

    `status` reads each row's status code, and `status_codes` (a spec's
    `ss.StatusCode`s) says what each means; without them a NaN is the only
    missing sample. `joins_previous` draws the piece joined to the piece
    before it, rather than after a break. `part` is the number of the part
    it is, for a piece of a recording (`part_pieces`); else None.

    `SeriesPiece.in_memory(values)` makes one of an array in memory; the
    other fields are changed with `dataclasses.replace`, which keeps the
    pyramid.
    """

    pyramid: Pyramid
    source: Any
    x_source: Any = field(default=None, repr=False)
    rows: tuple[int, int] | None = None
    x0: float = 0.0
    dx: float = 1.0
    status: Any = field(default=None, repr=False)
    status_codes: tuple[Any, ...] | None = None
    zone: str | None = None
    joins_previous: bool = False
    part: int | None = None

    @classmethod
    def in_memory(cls, values: np.ndarray, *, x: np.ndarray | None = None, **fields: Any) -> "SeriesPiece":
        """A piece of an array held in memory, its pyramid built now; writes
        no file. `fields` are the other fields (`x0`, `dx`, `rows`, ...).

        With `x` (as long as `values`, never decreasing, no NaN), the pyramid
        is built with x: row `k` goes at `x0 + x[k] * dx`. Without, row `k`
        goes at `x0 + (k - first row) * dx`."""
        pyramid, source, x_source = _in_memory(np.asarray(values), None if x is None else np.asarray(x))
        return cls(pyramid, source, x_source, **fields)

    @functools.cached_property
    def _status_map(self) -> _StatusMap | None:
        return None if self.status_codes is None else _StatusMap.of(self.status_codes)

    def __post_init__(self) -> None:
        if self.status_codes is not None:
            object.__setattr__(self, "status_codes", tuple(self.status_codes))
        length = self.pyramid.source_length
        if self.rows is None:
            object.__setattr__(self, "rows", (0, length))
        start, stop = self.rows
        if not 0 <= start < stop <= length:
            raise InvalidSeriesError(f"rows {start} to {stop} are not within the {length} samples")
        if self.source.length != length:
            raise InvalidSeriesError(f"the source has {self.source.length} samples but its pyramid has {length}")
        if self.pyramid.irregular_x:
            if self.x_source is None:
                raise InvalidSeriesError("a pyramid built with x needs the piece's x_source, which it was built from")
        elif self.x_source is not None:
            raise InvalidSeriesError("a piece with an x_source needs a pyramid built with x")
        if not self.dx > 0:
            raise InvalidSeriesError(f"dx must be positive, got {self.dx}")
        if (self.status is None) != (self.status_codes is None):
            raise InvalidSeriesError("a status source and status codes come together")

    @property
    def whole(self) -> bool:
        """Whether the piece is every row of its pyramid."""
        return self.rows == (0, self.pyramid.source_length)

    def query(self, x_start: float, x_end: float, target_buckets: int,
              timing: TimingProbeLike | None = None) -> QueryResult:
        """The piece's samples from `x_start` to `x_end` (`x_start <=
        x_end`), reduced to about `target_buckets` buckets (at least 1):
        from its pyramid's level for that width, or zoomed in far enough,
        from the samples themselves. A bucket at an end of the piece's rows
        holds only its rows."""
        return query(self, x_start, x_end, target_buckets, timing)

    def summarise(self) -> QueryResult:
        """The piece as one bucket. A whole piece is summarised from its
        pyramid's top level, reading no sample; part of one, from level 0 and
        at most two chunks of samples."""
        count = self.rows[1] - self.rows[0]
        lo, hi = self.x_range()
        if self.whole:
            top = self.pyramid.n_levels - 1
            low = float(np.fmin.reduce(self.pyramid.read(top, "y_min")))
            high = float(np.fmax.reduce(self.pyramid.read(top, "y_max")))
            missing = int(np.bitwise_or.reduce(self.pyramid.read(top, "missing")))
        else:
            _, low, high, missing, _, _ = summarise_rows(self, *self.rows)
        if np.isnan(low) and missing == 0:  # nothing but skipped samples
            return empty_result(count)
        return QueryResult(
            x=np.array([(lo + hi) / 2]), y_min=np.array([low]), y_max=np.array([high]),
            missing=np.array([missing], dtype=np.uint32), x_lo=np.array([lo]), x_hi=np.array([hi]),
            level=-1, from_cache=self.whole, raw=count == 1, sample_count=count,
        )

    # -- what a query reads

    def read_samples(self, start: int, stop: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(values as float64, NaN where not valid; missing-kind bits; not skipped) of some rows."""
        return read_samples(self.source, self.status, self._status_map, start, stop)

    def read_coords(self, start: int, stop: int) -> np.ndarray | None:
        """The rows' coordinates, over a pyramid built with x; else None."""
        return None if self.x_source is None else np.asarray(self.x_source.read(start, stop))

    def x_of_coord(self, coord: np.ndarray) -> np.ndarray:
        """Where on the axis coordinates (with x) or rows (without) go."""
        place = np.asarray(coord, dtype=np.float64)
        if self.x_source is None:
            place = place - self.rows[0]
        place = self.x0 + place * self.dx
        return local_days_to_utc(place, self.zone) if self.zone is not None else place

    def coord_of_x(self, x: float) -> float:
        """The coordinate (with x) or row (without) at axis place `x`."""
        if self.zone is not None:
            x = utc_to_local_days(x, self.zone)
        place = (x - self.x0) / self.dx
        return place if self.x_source is not None else self.rows[0] + place

    def x_range(self) -> tuple[float, float]:
        """Where its first and last samples go on x."""
        return self._x_range

    @functools.cached_property
    def _x_range(self) -> tuple[float, float]:
        start, stop = self.rows
        if self.x_source is None:
            first, last = start, stop - 1
        elif self.whole:
            top = self.pyramid.n_levels - 1
            first, last = self.pyramid.read(top, "x_min")[0], self.pyramid.read(top, "x_max")[-1]
        else:
            first, last = self.read_coords(start, start + 1)[0], self.read_coords(stop - 1, stop)[0]
        x = self.x_of_coord(np.array([first, last], dtype=np.float64))
        return float(x[0]), float(x[1])


def check_target_buckets(target_buckets: Any) -> None:
    if target_buckets is not None and not (isinstance(target_buckets, int) and target_buckets >= 1):
        raise ValueError(f"target_buckets is a whole number from 1, not {target_buckets!r}")


class PiecewiseView:
    """Several pieces, followed together through the views a plot shows of them.

    Call `frame` whenever the plot's x range or width changes. Pieces are
    drawn in the order given, with a break between each and the next unless
    the next `joins_previous`; with `gap_over` (in x units), also between
    neighbouring points further apart than it. A piece too narrow for a
    bucket of its own is widened to one, so that it can be seen.
    `target_buckets` caps the buckets across a view.

    `closes` are called, once each, by `close()` (or the end of a `with`),
    for what the pieces read from: `part_pieces`' `close`, say. After that
    it frames nothing. Pieces with status codes all have the same ones.
    """

    def __init__(self, pieces: Sequence[SeriesPiece], *, target_buckets: int | None = None,
                 timing: TimingProbeLike | None = None, gap_over: float | None = None,
                 closes: Sequence[Callable[[], None]] = ()) -> None:
        check_target_buckets(target_buckets)
        self.pieces = list(pieces)
        self.closed = False
        self._closes = list(closes)
        codes = {piece.status_codes for piece in self.pieces if piece.status_codes is not None}
        if len(codes) > 1:
            raise InvalidSeriesError("the pieces have different status codes: a view draws pieces with one set")
        self.status_codes: tuple[Any, ...] | None = codes.pop() if codes else None
        self.target_buckets = target_buckets
        self.timing = timing
        self.gap_over = gap_over
        self._drawn: tuple[float, float, int] | None = None
        # The whole of each piece as one bucket, kept once it has been needed.
        self._summaries: dict[int, QueryResult] = {}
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
        if self.closed:
            raise ValueError("this view is closed")
        x_start, x_end = sorted((x_start, x_end))
        buckets = self.buckets_for(width_px)
        drawn = (x_start, x_end, buckets)
        if not force and self._drawn == drawn:
            return None
        visible = np.flatnonzero((self._starts <= x_end) & (self._ends >= x_start))
        bucket_width = (x_end - x_start) / buckets
        results = [(int(index), self._query(int(index), x_start, x_end, bucket_width)) for index in visible]
        self._drawn = drawn
        return Frame.of(_joined(self.pieces, [(i, r) for i, r in results if len(r.x)], bucket_width, self.gap_over))

    def missing_styles(self, overrides: dict[int, MissingStyle] | None = None) -> dict[int, MissingStyle]:
        """How each kind of missing row is drawn, by kind (mask bit): a NaN as
        `DEFAULT_MISSING_STYLES` has it, and each absent status code with its
        label, marker (default a cross) and colour (default red), unless
        `overrides`, keyed by status code, says otherwise."""
        styles = dict(DEFAULT_MISSING_STYLES)
        overrides = dict(overrides or {})
        status_map = None if self.status_codes is None else _StatusMap.of(self.status_codes)
        for code in self.status_codes or ():
            if code.meaning != "absent":
                continue
            styles[status_map.kind_of(code.code)] = overrides.pop(code.code, None) or MissingStyle(
                label=code.label, marker=code.marker or "cross", color=code.color or MISSING_MARK_COLOR)
        if overrides:
            raise ValueError(f"missing_styles names status codes {sorted(overrides)}, which the series does "
                             "not list as absent")
        return styles

    def close(self) -> None:
        """Calls each of `closes`, once; it frames nothing more."""
        if self.closed:
            return
        self.closed = True
        closes, self._closes = self._closes, []
        for close in closes:
            close()

    def __enter__(self) -> "PiecewiseView":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _query(self, index: int, x_start: float, x_end: float, bucket_width: float) -> QueryResult:
        piece = self.pieces[index]
        start, end = self._starts[index], self._ends[index]
        if start >= x_start and end <= x_end and end - start <= bucket_width:
            if index not in self._summaries:
                self._summaries[index] = piece.summarise()
            return self._summaries[index]
        shown = min(end, x_end) - max(start, x_start)
        buckets = max(1, int(np.ceil(shown / bucket_width))) if bucket_width > 0 else 1
        return piece.query(x_start, x_end, buckets, self.timing)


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
        x, low, high, missing, lo, hi = result.x, result.y_min, result.y_max, result.missing, result.x_lo, result.x_hi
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

    x, low, high = join(0, np.float64), join(1, np.float64), join(2, np.float64)
    missing, lo, hi, breaks = join(3, np.uint32), join(4, np.float64), join(5, np.float64), join(6, bool)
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
