"""Plotting a seriessource `RecordingSpec` (doc/seriessource.md, section 13.2).

`RecordingView(spec, column)` follows one column of a recording through the
views a plot shows of it, with no plotting library: each (part, column) is a
`SeriesPiece` over a pyramid of its own, `<key>.h5` in the cache folder,
placed on x by the part's index (lightspeed.axis). `lightspeed.plot_series`
draws one with matplotlib.

The key is worked out from the spec alone, never by opening a file: the
arrays' seriessource identities (block checks for a checked file, so a moved
file keeps its pyramid; path, size and times for an unchecked one), what
shapes the stored coordinates, and what the status codes mean. Each reader
is then checked to have the identity its key was made from.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

import numpy as np
import seriessource as ss

from . import axis, constants
from .axis import axis_kind
from .cache import get_or_build, keep_within_limit, open_pyramid
from .cachedir import resolve_cache_dir
from .constants import SCHEMA_VERSION
from .exceptions import LightspeedError
from .pieces import PiecewiseView, SeriesPiece, check_target_buckets, read_samples
from .pyramid import Pyramid
from .status import _StatusMap
from .timing import TimingProbeLike
from .view import DEFAULT_MISSING_STYLES, MISSING_MARK_COLOR, Frame, MissingStyle

# The column types lightspeed draws; a category is drawn as its codes.
Y_TYPES = ("double", "integer", "natural", "boolean", "category")
_NUMBERS = ("double", "integer", "natural")


class _StoredX:
    """A part's coordinates, as its pyramid stores them: made from its
    index, or read from the index column and converted."""

    def __init__(self, index: Any, at: ss.PartIndex, column: Any, length: int) -> None:
        self._index, self._at, self._column = index, at, column
        self.dtype = axis.stored_dtype(index, column.dtype if column is not None else None)
        self.length = length

    def read_range(self, start: int, stop: int) -> np.ndarray:
        values = self._column.read_range(start, stop) if self._column is not None else None
        return axis.stored_x(self._index, self._at, start, stop, values)


class _Reads:
    """A part's reader, its errors marked with the array they came from
    (`error.array`), for the message saying what to do (`message_for`)."""

    def __init__(self, source: Any, array: ss.ArraySpec) -> None:
        self._source = source
        self._array = array
        self.dtype = source.dtype
        self.length = source.length

    def read_range(self, start: int, end: int) -> np.ndarray:
        try:
            return self._source.read_range(start, end)
        except ss.Error as error:
            if getattr(error, "array", None) is None:
                error.array = self._array
            raise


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


def _status_map(spec: ss.RecordingSpec) -> _StatusMap | None:
    return None if spec.status_codes is None else _StatusMap.of(spec.status_codes)


def _key(table: ss.Table, part: ss.Part, column: str, status_map: _StatusMap | None) -> tuple[str, dict[str, Any]]:
    """(the pyramid's name, the object it hashes) for one (part, column):
    from the spec alone, opening no file."""
    index = table.index

    def identity(name: str, array: ss.ArraySpec) -> str:
        dtype, nullable = table.columns[name].open_type()
        return array.identity(dtype, nullable=nullable)

    x_from = axis.x_from(index)
    if isinstance(index, ss.RegularCalendar):
        x_from["first"] = index.first_json(part.start, part.start_row)["period"]
    status = (part.status or {}).get(column)
    obj = {
        "lightspeedCache": SCHEMA_VERSION,
        "chunkSize": constants._CHUNK_SIZE,
        "y": identity(column, part.arrays[column]),
        "x": identity(index.column, part.arrays[index.column]) if index.column is not None else None,
        "xFrom": x_from,
        "status": status.identity("integer") if status is not None else None,
        "statusMap": status_map.fingerprint() if status is not None else None,
    }
    return ss.digest(obj)[:32], obj


def pyramid_keys(spec: ss.RecordingSpec, column: str | None = None) -> list[str]:
    """The names (`<key>.h5`) of a column's pyramids, one per part of its
    table, worked out without opening a file."""
    column = choose_column(spec, column)
    table = spec.table_of(column)
    status_map = _status_map(spec)
    return [_key(table, part, column, status_map)[0] for part in table.parts]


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


class RecordingView(PiecewiseView):
    """One column of a recording, followed through the views a plot shows
    of it; no plotting library needed. A `PiecewiseView` of a piece per
    part.

    Opening it builds the pyramid of each part that has none yet, and opens
    every array it reads (so a file missing or too short raises here); a
    build's errors are raised here too. `progress(done, total)` counts the
    rows of the parts being built. Call `frame` whenever the view's x range
    or width changes; it returns what to draw, or None if that is what was
    drawn last. Close it (or use it in a `with`) to close its files.

    `column` may be left out when the spec has one column that is not an
    index column. `target_buckets` caps the buckets across a view.
    """

    def __init__(
        self,
        spec: ss.RecordingSpec,
        column: str | None = None,
        *,
        cache_dir: str | os.PathLike[str] | None = None,
        target_buckets: int | None = None,
        progress: Callable[[int, int], None] | None = None,
        timing: TimingProbeLike | None = None,
    ) -> None:
        if not isinstance(spec, ss.RecordingSpec):
            raise TypeError(f"lightspeed plots a seriessource RecordingSpec, not {type(spec).__name__}")
        check_target_buckets(target_buckets)
        self.spec = spec
        self.column = choose_column(spec, column)
        self.table = spec.table_of(self.column)
        _check_types(self.table, self.column)
        self.axis_kind = axis_kind(self.table.index)
        self.status_map = _status_map(spec)
        self.closed = False
        self._pyramids: list[Pyramid] = []
        self._recording = spec.open()
        try:
            pieces = self._open(resolve_cache_dir(cache_dir), progress)
        except BaseException:
            self.close()
            raise
        super().__init__(pieces, target_buckets=target_buckets, timing=timing, gap_over=axis.gap_over(self.table.index))

    def _open(self, cache_dir: Path, progress: Callable[[int, int], None] | None) -> list[SeriesPiece]:
        table, column, index = self.table, self.column, self.table.index
        found = []  # (part reader, key, sources) for each part with rows
        for part in self._recording.table(table.name).parts():
            key, obj = _key(table, table.parts[part.number], column, self.status_map)
            found.append((part, key, self._sources(part, obj)))

        pyramids: dict[str, Pyramid | None] = {}
        for _, key, _ in found:
            if key not in pyramids:
                pyramids[key] = open_pyramid(cache_dir, key)
        to_build = {key: (part, sources) for part, key, sources in found if pyramids[key] is None}
        total = sum(part.row_count for part, _ in to_build.values())
        done = 0

        def counted(rows: int) -> None:
            nonlocal done
            done += rows
            progress(done, total)

        for key, (part, (y, x, status)) in to_build.items():
            status_map = self.status_map if status is not None else None

            def read(start: int, stop: int, y: Any = y, x: Any = x, status: Any = status,
                     status_map: Any = status_map) -> Any:
                values, bits, _ = read_samples(y, status, status_map, start, stop)
                return values, x.read_range(start, stop) if x is not None else None, bits

            hints = (_file_text(table.parts[part.number].arrays[column]),
                     f"table {table.name!r}, part {part.number}, column {column!r}")
            pyramids[key] = get_or_build(cache_dir, key, read, length=part.row_count,
                                         chunk_size=constants._CHUNK_SIZE, dtype=y.dtype,
                                         x_dtype=x.dtype if x is not None else None, hints=hints,
                                         progress=counted if progress is not None else None)
        self._pyramids = list(pyramids.values())
        if to_build:
            keep_within_limit(cache_dir, {pyramid.path for pyramid in self._pyramids})

        pieces = []
        for part, key, (y, x, status) in found:
            x0, dx, zone = axis.placement(index, part.index)
            pieces.append(SeriesPiece(pyramids[key], y, x0=x0, dx=dx, x_source=x, status=status,
                                      status_map=self.status_map if status is not None else None, zone=zone,
                                      joins_previous=part.joins_previous))
        return pieces

    def _sources(self, part: ss.PartReader, key: dict[str, Any]) -> tuple[Any, Any, Any]:
        """The part's y, x and status readers, opened, each checked to have
        the identity its key was made from."""
        table, column, index = self.table, self.column, self.table.index
        spec_part = table.parts[part.number]
        where = f"table {table.name!r}, part {part.number}"

        def opened(source: Any, array: ss.ArraySpec, identity: str, name: str) -> Any:
            if source.identity() != identity:
                raise ss.SourceChangedError(f"{where}, {name}: {_file_text(array)} changed while it was being "
                                            "opened: plot it again")
            return _Reads(source, array)

        y = part.arrays[column]
        if y.dtype == np.dtype(object):
            raise ValueError(f"column {column!r} is text in its file; a category column is drawn as its codes, "
                             "so give it categories")
        y = opened(y, spec_part.arrays[column], key["y"], repr(column))
        x = None
        if key["xFrom"] is not None:
            source = None
            if index.column is not None:
                source = opened(part.arrays[index.column], spec_part.arrays[index.column], key["x"],
                                repr(index.column))
            x = _StoredX(index, part.index, source, part.row_count)
        status = None
        if column in (spec_part.status or {}):
            status = opened(part.status[column], spec_part.status[column], key["status"], f"status of {column!r}")
        return y, x, status

    # -- drawing

    def frame(self, x_start: float, x_end: float, width_px: float | None = None, *, force: bool = False) -> Frame | None:
        """What to draw from `x_start` to `x_end` across `width_px` pixels, or
        None if that is what was drawn last (unless `force`)."""
        if self.closed:
            raise LightspeedError("this RecordingView is closed")
        return super().frame(x_start, x_end, width_px, force=force)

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
        """Closes its files; it draws nothing more."""
        if self.closed:
            return
        self.closed = True
        for pyramid in self._pyramids:
            pyramid.close()
        self._pyramids = []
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
