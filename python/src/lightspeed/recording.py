"""Plotting a seriessource `RecordingSpec` (doc/seriessource.md, section 13.2).

`RecordingView(spec, column)` follows one column of a recording through the
views a plot shows of it, with no plotting library: each (part, column) is a
`SeriesPiece` over a pyramid of its own, `<key>.h5` in the cache folder,
placed on x by the part's index. `lightspeed.plot_series` draws one with
matplotlib.

The key is worked out from the spec alone, never by opening a file: the
arrays' seriessource identities (block checks for a checked file, so a moved
file keeps its pyramid; path, size and times for an unchecked one), how x is
made from the index, and what the status codes mean. Each reader is then
checked to have the identity its key was made from.
"""

from __future__ import annotations

import datetime
import os
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

import numpy as np
import seriessource as ss
from seriessource.timeindex import SECONDS, Period, parse_duration, parse_period, parse_start

from .cache import CacheHandle, get_or_build, open_cache
from .cachedir import resolve_cache_dir
from .exceptions import LightspeedError
from .constants import DEFAULT_CHUNK_SIZE, SCHEMA_VERSION, STREAM_BLOCK
from .pieces import PiecewiseView, SeriesPiece
from .status import StatusMap, kind_bits, masked_values, sample_kinds
from .timing import TimingProbeLike
from .view import DEFAULT_MISSING_STYLES, MISSING_MARK_COLOR, Frame, MissingStyle

# The column types lightspeed draws; a category is drawn as its codes.
Y_TYPES = ("double", "integer", "natural", "boolean", "category")
_NUMBERS = ("double", "integer", "natural")


# --- x ------------------------------------------------------------------------


def _clock_or_unit(start: str) -> str | None:
    """None for a moment; the unit of an elapsed time ("0 us" is "us")."""
    return None if parse_start(start, "start").clock else start.split(" ")[1]


def axis_kind(index: Any) -> str:
    """The kind of x axis a seriessource index draws on: `utc` (days since
    1970, UTC, as matplotlib's dates), `elapsed <unit>` (numbers in the
    start's unit), `dates` (days, no time zone) or `number`. Two series
    share an axis only if their kinds are equal."""
    if isinstance(index, ss.RegularTime) or (isinstance(index, ss.IrregularTime) and index.unit is not None):
        unit = _clock_or_unit(index.start or "0 s")
        return "utc" if unit is None else f"elapsed {unit}"
    if isinstance(index, ss.IrregularTime):
        return "utc"
    if isinstance(index, (ss.RegularCalendar, ss.IrregularCalendar)):
        return "utc" if index.time_zone is not None else "dates"
    return "number"


def _seconds_per_unit(index: Any) -> Fraction:
    """Seconds in one unit of a time index's axis: a day on a clock."""
    unit = _clock_or_unit(index.start or "0 s")
    return Fraction(86400) if unit is None else SECONDS[unit]


def _placement(index: Any, at: ss.PartIndex) -> tuple[float, float, str | None]:
    """(x0, dx, zone) placing a part's rows (or coordinates) on its axis."""
    kind = index.kind
    if kind == "regularTime":
        scale = _seconds_per_unit(index)
        return float(at.first / scale), float(at.step / scale), None
    if kind == "irregularTime":
        if index.unit is None:  # int64 nanoseconds since 1970
            return 0.0, 1 / 86_400e9, None
        scale = _seconds_per_unit(index)
        return float(at.start / scale), float(SECONDS[index.unit] / scale), None
    if kind in ("regularInt", "regularFloat"):
        return float(at.first), float(at.step), None
    if kind == "none":
        return float(at.first), 1.0, None
    if kind in ("regularCalendar", "irregularCalendar"):
        return 0.0, 1.0, index.time_zone
    return 0.0, 1.0, None  # irregularArray: the values


def _x_from(index: Any) -> str | None:
    """How the pyramid's x is made: from a column's values, date-times as
    nanoseconds, calendar periods as day numbers; None for a pyramid
    without x."""
    if isinstance(index, ss.IrregularTime):
        return "ns" if index.unit is None else "values"
    if isinstance(index, (ss.RegularCalendar, ss.IrregularCalendar)):
        return "calendar"
    if isinstance(index, ss.IrregularArray):
        return "values"
    return None


_EPOCH = datetime.date(1970, 1, 1).toordinal()


def _day_of(period: Period, anchor: str) -> int:
    """Days since 1970 of the point of `period` its readings are drawn at."""
    start = period.first_day().toordinal() - _EPOCH
    if anchor == "periodStart":
        return start
    end = (period + 1).first_day().toordinal() - _EPOCH
    return end if anchor == "periodEnd" else (start + end) // 2


def _next_period(days: np.ndarray, unit: str) -> np.ndarray:
    if unit in ("day", "week"):
        return days + (1 if unit == "day" else 7)
    months = {"month": 1, "quarter": 3, "year": 12}[unit]
    return (days.astype("datetime64[M]") + months).astype("datetime64[D]").view(np.int64)


def _calendar_days(values: np.ndarray, index: Any) -> np.ndarray:
    """An irregularCalendar column's values as day numbers."""
    anchor = index.render_anchor or "periodStart"
    if index.unit is None:  # calendarPeriod strings
        return np.array([_day_of(parse_period(text, "a period"), anchor) for text in values.tolist()], dtype=np.int64)
    start = values.view(np.int64)
    if anchor == "periodStart":
        return start
    end = _next_period(start, index.unit)
    return end if anchor == "periodEnd" else (start + end) // 2


class _RegularCalendarX:
    """The day numbers of a regularCalendar part's rows: made, not read."""

    dtype = np.dtype(np.int64)

    def __init__(self, index: Any, at: ss.PartIndex, length: int) -> None:
        self._first = parse_period(at.first, "a period")
        self._step = at.step
        self._anchor = index.render_anchor or "periodStart"
        self.length = length

    def read_range(self, start: int, end: int) -> np.ndarray:
        first = self._first
        return np.array([_day_of(Period(first.kind, first.ordinal + row * self._step), self._anchor)
                         for row in range(start, end)], dtype=np.int64)


class _Reads:
    """A part's reader, as a piece reads it: converted if need be, and its
    errors marked with the array they came from (`error.array`), for the
    message saying what to do (`message_for`)."""

    def __init__(self, source: Any, array: ss.ArraySpec | None, dtype: np.dtype,
                 convert: Callable[[np.ndarray], np.ndarray] | None = None) -> None:
        self._source = source
        self._array = array
        self._convert = convert
        self.dtype = np.dtype(dtype)
        self.length = source.length

    def read_range(self, start: int, end: int) -> np.ndarray:
        try:
            values = self._source.read_range(start, end)
        except ss.Error as error:
            if getattr(error, "array", None) is None:
                error.array = self._array
            raise
        return self._convert(values) if self._convert is not None else values

    def close(self) -> None:
        pass  # the recording closes its readers


# --- which column, and its key -------------------------------------------------


def choose_column(spec: ss.RecordingSpec, column: str | None) -> str:
    """`column`, checked to be in `spec`; or, left out, the one column that
    is not an index column. Otherwise ValueError, naming the columns."""
    names = [c.name for table in spec.tables for c in table.columns]
    if column is None:
        data = [c.name for table in spec.tables for c in table.columns if c.name != table.index.column]
        if len(data) == 1:
            return data[0]
        many = "more than one column" if data else "no column"
        raise ValueError(f"{spec.id} has {many} to plot: name one with column= "
                         f"({', '.join(map(repr, data or names))})")
    if column not in names:
        raise ValueError(f"{spec.id} has no column {column!r}; its columns are {', '.join(map(repr, names))}")
    return column


def status_map_of(spec: ss.RecordingSpec) -> StatusMap | None:
    """The spec's status codes as a `StatusMap`: absent codes take mask bits
    in the order they are listed."""
    if spec.status_codes is None:
        return None
    return StatusMap.from_meanings([(code.code, code.meaning) for code in spec.status_codes])


def _key(table: ss.Table, part: ss.Part, column: str, chunk_size: int,
         status_map: StatusMap | None) -> tuple[str, dict[str, Any]]:
    """(the pyramid's name, the object it hashes) for one (part, column):
    from the spec alone, opening no file."""
    index = table.index

    def identity(name: str, array: ss.ArraySpec) -> str:
        dtype, nullable = table.columns[name].open_type()
        return array.identity(dtype, nullable=nullable)

    x_from = _x_from(index)
    status = (part.status or {}).get(column)
    obj = {
        "lightspeedCache": SCHEMA_VERSION,
        "chunkSize": chunk_size,
        "y": identity(column, part.arrays[column]),
        "x": identity(index.column, part.arrays[index.column]) if index.column is not None else None,
        "xFrom": None if x_from is None else {"from": x_from, "index": index.identity_json(),
                                              "first": index.first_json(part.start, part.start_row)},
        "status": status.identity("integer") if status is not None else None,
        "statusMap": status_map.fingerprint() if status is not None else None,
    }
    return ss.digest(obj)[:32], obj


def pyramid_keys(spec: ss.RecordingSpec, column: str | None = None, *,
                 chunk_size: int = DEFAULT_CHUNK_SIZE) -> list[str]:
    """The names (`<key>.h5`) of a column's pyramids, one per part of its
    table, worked out without opening a file."""
    column = choose_column(spec, column)
    table = spec.table_of(column)
    status_map = status_map_of(spec)
    return [_key(table, part, column, chunk_size, status_map)[0] for part in table.parts]


def _check_types(table: ss.Table, column: str) -> None:
    dtype = table.columns[column].dtype
    if dtype not in Y_TYPES:
        raise ValueError(f"column {column!r} is {dtype}; lightspeed draws {', '.join(Y_TYPES)} columns")
    index = table.index
    if isinstance(index, ss.IrregularArray) and table.columns[index.column].dtype not in _NUMBERS:
        raise ValueError(f"table {table.name!r} is placed by {index.column!r}, a "
                         f"{table.columns[index.column].dtype} column; lightspeed draws an irregularArray index of "
                         "numbers only")


# --- the view ---------------------------------------------------------------------


class RecordingView:
    """One column of a recording, followed through the views a plot shows
    of it; no plotting library needed.

    Opening it builds the pyramid of each part that has none yet, and opens
    every array it reads (so a file missing or too short raises here); a
    build's errors are raised here too. `progress(done, total)` counts the
    rows of the parts being built. Call `frame` whenever the view's x range
    or width changes; it returns what to draw, or None if that is what was
    drawn last. Close it (or use it in a `with`) to close its files and
    pyramids.

    `column` may be left out when the spec has one column that is not an
    index column. `chunk_size` is the pyramid's (lightspeed's setting, not
    the spec's), and `target_buckets` caps the buckets across a view.
    """

    def __init__(
        self,
        spec: ss.RecordingSpec,
        column: str | None = None,
        *,
        cache_dir: str | os.PathLike[str] | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        target_buckets: int | None = None,
        progress: Callable[[int, int], None] | None = None,
        timing: TimingProbeLike | None = None,
    ) -> None:
        if not isinstance(spec, ss.RecordingSpec):
            raise TypeError(f"lightspeed plots a seriessource RecordingSpec, not {type(spec).__name__}")
        self.spec = spec
        self.column = choose_column(spec, column)
        self.table = spec.table_of(self.column)
        _check_types(self.table, self.column)
        self.axis_kind = axis_kind(self.table.index)
        self.status_map = status_map_of(spec)
        self.closed = False
        self._handles: list[CacheHandle] = []
        self._recording = spec.open()
        try:
            self.pieces = self._open(resolve_cache_dir(cache_dir), chunk_size, progress)
        except BaseException:
            self.close()
            raise
        self._view = PiecewiseView(self.pieces, target_buckets=target_buckets, timing=timing,
                                   gap_over=self._gap_over())

    # -- opening

    def _open(self, cache_dir: Path, chunk_size: int, progress: Callable[[int, int], None] | None) -> list[SeriesPiece]:
        table, column, index = self.table, self.column, self.table.index
        found = []  # (part reader, key, sources) for each part with rows
        for part in self._recording.table(table.name).parts():
            key, obj = _key(table, table.parts[part.number], column, chunk_size, self.status_map)
            found.append((part, key, self._sources(part, obj)))

        handles: dict[str, CacheHandle | None] = {}
        for _, key, _ in found:
            if key not in handles:
                handles[key] = open_cache(cache_dir, key)
                if handles[key] is not None:
                    self._handles.append(handles[key])
        to_build = {key: (part, sources) for part, key, sources in found if handles[key] is None}
        total = sum(part.row_count for part, _ in to_build.values())
        done = 0

        def counted(rows: int) -> None:
            nonlocal done
            done += rows
            progress(done, total)

        for key, (part, sources) in to_build.items():
            y, x, status = sources
            where = f"table {table.name!r}, part {part.number}, column {column!r}"
            handles[key] = get_or_build(
                cache_dir, key, self._blocks(y, x, status), length=part.row_count, chunk_size=chunk_size,
                dtype=y.dtype, x_dtype=x.dtype if x is not None else None,
                hints=(_file_text(table.parts[part.number].arrays[column]), where),
                progress=counted if progress is not None else None)
            self._handles.append(handles[key])

        pieces = []
        for part, key, (y, x, status) in found:
            x0, dx, zone = _placement(index, part.index)
            pieces.append(SeriesPiece(handles[key], y, x0=x0, dx=dx, x_source=x, status=status,
                                      status_map=self.status_map if status is not None else None, zone=zone,
                                      joins_previous=part.joins_previous))
        return pieces

    def _sources(self, part: ss.PartReader, key: dict[str, Any]) -> tuple[_Reads, Any, _Reads | None]:
        """The part's y, x and status readers, opened, each checked to have
        the identity its key was made from."""
        table, column, index = self.table, self.column, self.table.index
        spec_part = table.parts[part.number]
        where = f"table {table.name!r}, part {part.number}"

        def opened(source: Any, array: ss.ArraySpec, identity: str, name: str) -> Any:
            if source.identity() != identity:
                raise ss.SourceChangedError(f"{where}, {name}: {_file_text(array)} changed while it was being "
                                            "opened: plot it again")
            return source

        y = part.arrays[column]
        if y.dtype == np.dtype(object):
            raise ValueError(f"column {column!r} is text in its file; a category column is drawn as its codes, "
                             "so give it categories")
        y = _Reads(opened(y, spec_part.arrays[column], key["y"], repr(column)), spec_part.arrays[column], y.dtype)

        x = None
        if isinstance(index, ss.RegularCalendar):
            x = _RegularCalendarX(index, part.index, part.row_count)
        elif index.column is not None:
            array = spec_part.arrays[index.column]
            source = opened(part.arrays[index.column], array, key["x"], repr(index.column))
            if isinstance(index, ss.IrregularCalendar):
                x = _Reads(source, array, np.int64, lambda values: _calendar_days(values, index))
            elif isinstance(index, ss.IrregularTime) and index.unit is None:
                x = _Reads(source, array, np.int64, lambda values: values.view(np.int64))
            else:
                x = _Reads(source, array, source.dtype)

        status = None
        if column in (spec_part.status or {}):
            array = spec_part.status[column]
            status = _Reads(opened(part.status[column], array, key["status"], f"status of {column!r}"), array,
                            np.int64)
        return y, x, status

    def _blocks(self, y: _Reads, x: Any, status: _Reads | None) -> Callable[[], Any]:
        status_map = self.status_map if status is not None else None

        def blocks() -> Any:
            for start in range(0, y.length, STREAM_BLOCK):
                end = min(start + STREAM_BLOCK, y.length)
                values = y.read_range(start, end)
                kinds = sample_kinds(values, status.read_range(start, end) if status is not None else None, status_map)
                yield masked_values(values, kinds), x.read_range(start, end) if x is not None else None, kind_bits(kinds)
        return blocks

    def _gap_over(self) -> float | None:
        index = self.table.index
        if not isinstance(index, ss.IrregularTime) or index.gap_over is None:
            return None
        scale = Fraction(86400) if index.unit is None else _seconds_per_unit(index)
        return float(parse_duration(index.gap_over, "gapOver") / scale)

    # -- drawing

    def full_x_range(self) -> tuple[float, float] | None:
        """The x of the column's first and last rows; None if it has none."""
        return self._view.full_x_range()

    def buckets_for(self, width_px: float | None) -> int:
        return self._view.buckets_for(width_px)

    def frame(self, x_start: float, x_end: float, width_px: float | None = None, *, force: bool = False) -> Frame | None:
        """What to draw from `x_start` to `x_end` across `width_px` pixels, or
        None if that is what was drawn last (unless `force`)."""
        if self.closed:
            raise LightspeedError("this RecordingView is closed")
        return self._view.frame(x_start, x_end, width_px, force=force)

    def missing_styles(self, overrides: dict[int, MissingStyle] | None = None) -> dict[int, MissingStyle]:
        """How each kind of missing row is drawn, by kind (mask bit): a NaN as
        `DEFAULT_MISSING_STYLES` has it, and each absent status code with its
        label, marker (default a cross) and colour (default red), unless
        `overrides`, keyed by status code, says otherwise."""
        styles = dict(DEFAULT_MISSING_STYLES)
        overrides = dict(overrides or {})
        for code in self.spec.status_codes or ():
            if code.meaning != "absent":
                continue
            kind = self.status_map.kind_of(code.code)
            styles[kind] = overrides.pop(code.code, None) or MissingStyle(
                label=code.label, marker=code.marker or "cross", color=code.color or MISSING_MARK_COLOR)
        if overrides:
            raise ValueError(f"missing_styles names status codes {sorted(overrides)}, which {self.spec.id} does "
                             "not list as absent")
        return styles

    # -- closing

    def close(self) -> None:
        """Closes its files and pyramids; it draws nothing more."""
        if self.closed:
            return
        self.closed = True
        for handle in self._handles:
            handle.close()
        self._handles = []
        self._recording.close()

    def __enter__(self) -> "RecordingView":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


# --- what to tell the user -----------------------------------------------------


def _file_text(array: ss.ArraySpec | None) -> str:
    file = getattr(array, "file", None)
    if isinstance(file, ss.Url):
        return file.url
    path = getattr(file, "path", None)
    return os.path.basename(path) if path is not None else str(file)


def _size(count: int) -> str:
    if count < 1000:
        return f"{count} bytes"
    for unit in ("kB", "MB", "GB", "TB"):
        count /= 1000
        if count < 1000 or unit == "TB":
            return f"{count:.3g} {unit}"
    raise AssertionError


def message_for(error: BaseException) -> str:
    """What a series' badge says when drawing it raised `error`: what will
    fix it."""
    array = getattr(error, "array", None)
    if array is None:
        return str(error)
    file = array.file
    if isinstance(error, ss.SourceMissingError) and isinstance(file, ss.Url):
        return f"not downloaded ({_size(file.size_bytes)} from {urlsplit(file.url).hostname})"
    name = _file_text(array)
    if isinstance(error, ss.SourceMissingError):
        return f"{name} is missing: restore the file, or plot another spec"
    if array.check is not None:
        block = getattr(error, "block", None)
        where = f" (block {block})" if block is not None else ""
        return f"{name} is not the data this spec was checked against{where}: restore the file, or make the spec again"
    return f"{name} changed on disk: plot it again"
