"""Plotting a seriessource `RecordingSpec` (doc/seriessource.md, section 13.2).

`RecordingView(spec, column)` follows one column of a recording through the
views a plot shows of it, with no plotting library: each (part, column) is a
`SeriesPiece` over a pyramid of its own, `<key>.h5` in the cache folder,
placed on x by the part's x (lightspeed.axis). `lightspeed.mpl.plot_series`
draws one with matplotlib.

The key is worked out from the spec alone, never by opening a file: the
arrays' seriessource identities (block checks for a checked file, so a moved
file keeps its pyramid; path, size and times for an unchecked one), what
shapes the stored coordinates (none for a range of moments or numbers: it is
placed, not stored), and what the status codes mean. Each reader
is then checked to have the identity its key was made from.
"""

from __future__ import annotations

import os
from pathlib import Path
from collections.abc import Callable, Sequence
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import seriessource as ss

from . import axis, constants
from .cache import get_or_build, keep_within_limit, open_pyramid
from .cachefolder import resolve_cache_folder
from .constants import SCHEMA_VERSION
from .pieces import PiecewiseView, SeriesPiece, check_target_buckets, read_samples
from .pyramid import Pyramid
from .status import _StatusMap
from .timing import TimingProbeLike

# The column types lightspeed draws; a category is drawn as its codes.
Y_TYPES = ("double", "integer", "natural", "boolean", "category")


class _StoredX:
    """A part's coordinates, as its pyramid stores them: its x values,
    converted, or a calendar range's days."""

    def __init__(self, part: ss.PartReader, x: Any) -> None:
        self._table, self._x = part.table, x
        self.dtype = axis.stored_dtype(part)
        self.length = part.row_count

    def read(self, start: int, stop: int) -> np.ndarray:
        return axis.stored_x(self._table, self._x, start, stop)


# --- which column, and its key -------------------------------------------------


def choose_column(spec: ss.RecordingSpec, column: str | None) -> str:
    """`column`, checked to be in `spec`; or, left out, the one column that
    is not an x column. Otherwise ValueError, naming the columns."""
    names = [c.name for table in spec.tables for c in table.columns]
    if column is None:
        data = [c.name for table in spec.tables for c in table.columns if c.name != table.x]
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


def _key(table: ss.Table, number: int, column: str, status_map: _StatusMap | None) -> tuple[str, dict[str, Any]]:
    """(the pyramid's name, the object it hashes) for one (part, column):
    from the spec alone, opening no file."""
    part = table.parts[number]
    x_from = axis.x_from(table, number)
    status = (part.status or {}).get(column)
    obj = {
        "lightspeedCache": SCHEMA_VERSION,
        "chunkSize": constants._CHUNK_SIZE,
        "y": table.array_identity(number, "arrays", column),
        "x": table.array_identity(number, "arrays", table.x) if x_from is not None else None,
        "xFrom": x_from,
        "status": table.array_identity(number, "status", column) if status is not None else None,
        "statusMap": status_map.to_json() if status is not None else None,
    }
    return ss.digest(obj)[:32], obj


def pyramid_keys(spec: ss.RecordingSpec, column: str | None = None) -> list[str]:
    """The names (`<key>.h5`) of a column's pyramids, one per part of its
    table, worked out without opening a file."""
    column = choose_column(spec, column)
    table = spec.table_of(column)
    status_map = _status_map(spec)
    return [_key(table, number, column, status_map)[0] for number in range(len(table.parts))]


def _check_types(table: ss.Table, column: str) -> None:
    dtype = table.columns[column].dtype
    if dtype not in Y_TYPES:
        raise ValueError(f"column {column!r} is {dtype}; lightspeed draws {', '.join(Y_TYPES)} columns")


# --- the view ---------------------------------------------------------------------


def part_pieces(
    spec: ss.RecordingSpec,
    column: str | None = None,
    *,
    parts: Sequence[int] | None = None,
    cache_folder: str | os.PathLike[str] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[dict[int, SeriesPiece], Callable[[], None]]:
    """({part number: SeriesPiece}, close): a piece for each of `parts` (all,
    left out) of a column of a recording, with rows; a part with none has no
    piece. Each piece's `part` is its number.

    Builds the pyramid of each of those parts that has none yet, and opens
    every array they read (so a file missing or too short raises here); a
    build's errors are raised here too. `progress(done, total)` counts the
    rows of the parts being built. `close()` closes their files: hand it to
    a `PiecewiseView` (`closes=[close]`), or call it when done.

    `column` may be left out when the spec has one column that is not an x
    column. A part number not in the column's table is a ValueError.
    """
    if not isinstance(spec, ss.RecordingSpec):
        raise TypeError(f"lightspeed plots a seriessource RecordingSpec, not {type(spec).__name__}")
    column = choose_column(spec, column)
    table = spec.table_of(column)
    _check_types(table, column)
    wanted = None
    if parts is not None:
        wanted = set(parts)
        bad = sorted(number for number in wanted if not (isinstance(number, int) and 0 <= number < len(table.parts)))
        if bad:
            raise ValueError(f"table {table.name!r} has parts 0 to {len(table.parts) - 1}, not {bad}")
    pyramids: list[Pyramid] = []
    recording = spec.open()

    def close() -> None:
        for pyramid in pyramids:
            pyramid.close()
        pyramids.clear()
        recording.close()

    try:
        pieces = _open(spec, table, column, recording, wanted, resolve_cache_folder(cache_folder), progress, pyramids)
    except BaseException:
        close()
        raise
    return pieces, close


def _open(spec: ss.RecordingSpec, table: ss.Table, column: str, recording: ss.Recording, wanted: set[int] | None,
          cache_folder: Path, progress: Callable[[int, int], None] | None,
          opened: list[Pyramid]) -> dict[int, SeriesPiece]:
    status_map = _status_map(spec)
    found = []  # (part reader, key, sources) for each part with rows
    for part in recording.tables[table.name].parts():
        if wanted is None or part.number in wanted:
            key, obj = _key(table, part.number, column, status_map)
            found.append((part, key, _sources(table, column, part, obj)))

    pyramids: dict[str, Pyramid | None] = {}
    for _, key, _ in found:
        if key not in pyramids:
            pyramids[key] = open_pyramid(cache_folder, key)
            if pyramids[key] is not None:
                opened.append(pyramids[key])
    to_build = {key: (part, sources) for part, key, sources in found if pyramids[key] is None}
    total = sum(part.row_count for part, _ in to_build.values())
    done = 0

    def counted(rows: int) -> None:
        nonlocal done
        done += rows
        progress(done, total)

    for key, (part, (y, x, status)) in to_build.items():
        part_map = status_map if status is not None else None

        def read(start: int, stop: int, y: Any = y, x: Any = x, status: Any = status,
                 status_map: Any = part_map) -> Any:
            values, bits, _ = read_samples(y, status, status_map, start, stop)
            return values, x.read(start, stop) if x is not None else None, bits

        hints = (_file_text(table.parts[part.number].arrays[column]),
                 f"table {table.name!r}, part {part.number}, column {column!r}")
        pyramids[key] = get_or_build(cache_folder, key, read, length=part.row_count,
                                     chunk_size=constants._CHUNK_SIZE, dtype=y.dtype,
                                     x_dtype=x.dtype if x is not None else None, hints=hints,
                                     progress=counted if progress is not None else None)
        opened.append(pyramids[key])
    if to_build:
        keep_within_limit(cache_folder, {pyramid.path for pyramid in opened})

    pieces = {}
    for part, key, (y, x, status) in found:
        x0, dx, zone = axis.placement(part)
        pieces[part.number] = SeriesPiece(
            pyramids[key], y, x0=x0, dx=dx, x_source=x, status=status,
            status_codes=spec.status_codes if status is not None else None, zone=zone,
            joins_previous=part.joins_previous, part=part.number)
    return pieces


def _sources(table: ss.Table, column: str, part: ss.PartReader, key: dict[str, Any]) -> tuple[Any, Any, Any]:
    """The part's y, x and status readers, opened, each checked to have
    the identity its key was made from."""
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
    y = opened(y, spec_part.arrays[column], key["y"], repr(column))
    x = None
    if key["xFrom"] is not None:
        source = part.x
        if not isinstance(source, ss.RangeSource):
            source = opened(source, spec_part.arrays[table.x], key["x"], repr(table.x))
        x = _StoredX(part, source)
    status = None
    if column in (spec_part.status or {}):
        status = opened(part.status[column], spec_part.status[column], key["status"], f"status of {column!r}")
    return y, x, status


# --- the view ---------------------------------------------------------------------


class RecordingView(PiecewiseView):
    """One column of a recording, followed through the views a plot shows
    of it; no plotting library needed. A `PiecewiseView` of every piece of
    `part_pieces(spec, column)`, which it closes.

    Opening it builds the pyramid of each part that has none yet, and opens
    every array it reads (so a file missing or too short raises here); a
    build's errors are raised here too. `progress(done, total)` counts the
    rows of the parts being built. Call `frame` whenever the view's x range
    or width changes; it returns what to draw, or None if that is what was
    drawn last. Close it (or use it in a `with`) to close its files.

    `column` may be left out when the spec has one column that is not an x
    column. `target_buckets` caps the buckets across a view.
    """

    def __init__(
        self,
        spec: ss.RecordingSpec,
        column: str | None = None,
        *,
        cache_folder: str | os.PathLike[str] | None = None,
        target_buckets: int | None = None,
        progress: Callable[[int, int], None] | None = None,
        timing: TimingProbeLike | None = None,
    ) -> None:
        check_target_buckets(target_buckets)
        pieces, close = part_pieces(spec, column, cache_folder=cache_folder, progress=progress)
        self.spec = spec
        self.column = choose_column(spec, column)
        self.table = spec.table_of(self.column)
        self.axis_kind = ss.axis_kind(self.table)
        super().__init__(list(pieces.values()), target_buckets=target_buckets, timing=timing,
                         gap_over=axis.gap_over(self.table), closes=[close])

    def __enter__(self) -> "RecordingView":
        return self


# --- what to tell the user -----------------------------------------------------


def _file_text(array: ss.ArraySpec | None) -> str:
    file = getattr(array, "file", None)
    if isinstance(file, ss.Url):
        return file.url
    path = getattr(file, "path", None)
    return os.path.basename(path) if path is not None else str(file)


def message_for(error: BaseException) -> str:
    """What a series' badge says when drawing it raised `error`: what will
    fix it."""
    array = getattr(error, "array", None)
    if array is None:
        return str(error)
    file = array.file
    if isinstance(error, ss.SourceMissingError) and isinstance(file, ss.Url):
        return f"not downloaded ({ss.format_size(file.size_bytes)} from {urlsplit(file.url).hostname})"
    name = _file_text(array)
    if isinstance(error, ss.SourceMissingError):
        return f"{name} is missing: restore the file, or plot another spec"
    if array.check is not None:
        block = getattr(error, "block", None)
        where = f" (block {block})" if block is not None else ""
        return f"{name} is not the data this spec was checked against{where}: restore the file, or make the spec again"
    return f"{name} changed on disk: plot it again"
