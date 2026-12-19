"""Writing: `RecordingWriter` (doc/seriessource.md, section 12).

A writer writes arrays to files, a block of 65,536 rows at a time, hashing
each block on the way, and gives back the checked `RecordingSpec` that reads
them. An HDF5 file holds its own spec (the dataset `/seriessource.json`,
naming its file as `{"kind": "self"}`); a CSV has its spec beside it as an
`.ssrec`. A file appears only when complete: it is written under a hidden
temporary name and renamed on `close()`. With `rollover`, the writer writes
a series of files, each holding its own spec, and `out.template` reads them
all.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import string
from dataclasses import KW_ONLY, dataclass, replace
from fractions import Fraction
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from .arrays import BlockCheck, Block, Hdf5, _h5py
from .arrays2d import Array2D
from .csvarrays import CsvBlock, CsvCheck, Csv, CsvFormat
from .errors import SpecError
from .files import Path, refuse_existing, write_json_atomic
from .jsontext import write_json
from .hashing import BLOCK_ROWS, hash_values, type_name
from .helpers import _default_id, _default_name, x_range as x_range_of
from .images import Image, ImageAxis
from .recordings import VALID_ABSENT, Column, Columns, Part, RecordingSpec, StatusCode, Table, check_id
from .ranges import NUMBER_TYPES, SECONDS, Range, RangeX, parse_duration, resolve_range
from .values import as_input, normal

_TEMPORARY = ".seriessource-tmp"
HDF5_EXTENSIONS = (".h5", ".hdf5")
SPEC_DATASET = "seriessource.json"


# --- options (section 12.2) -------------------------------------------------------


@dataclass(frozen=True)
class EveryRows:
    """Roll over to a new file every `rows` rows."""

    rows: int

    def __post_init__(self) -> None:
        if not isinstance(self.rows, int) or isinstance(self.rows, bool) or self.rows < 1:
            raise ValueError(f"EveryRows takes a whole number of rows from 1, not {self.rows!r}")


@dataclass(frozen=True)
class Every:
    """Roll over to a new file every `duration` of data time ("1 h"): files
    are cut where a row's time reaches a whole multiple of it (counted from
    1970-01-01T00:00:00Z for moments, from 0 for elapsed times), so the
    same data always rolls the same way."""

    duration: str

    def __post_init__(self) -> None:
        try:
            seconds = parse_duration(self.duration, "Every's duration")
        except SpecError as error:
            raise ValueError(str(error)) from None
        if seconds <= 0:
            raise ValueError("Every's duration must be more than 0")

    @property
    def seconds(self) -> Fraction:
        return parse_duration(self.duration, "Every's duration")


@dataclass(frozen=True)
class Hdf5Options:
    """How HDF5 files are written: no compression (the default), or gzip at
    `level` 1 to 9 with the shuffle filter, which every HDF5 library reads."""

    _: KW_ONLY
    compression: str | None = None
    level: int = 4

    def __post_init__(self) -> None:
        if self.compression not in (None, "gzip"):
            raise ValueError(f"compression is None or \"gzip\", not {self.compression!r}: other filters need "
                             "plugins a reader may not have")
        if not isinstance(self.level, int) or isinstance(self.level, bool) or not 1 <= self.level <= 9:
            raise ValueError(f"gzip's level is 1 to 9, not {self.level!r}")


@dataclass(frozen=True)
class CsvOptions:
    """How CSV files are written: the reader's format (section 5.4), so the
    spec reads back exactly what was written. A header is always written;
    `units_row` adds a row of units under it."""

    _: KW_ONLY
    delimiter: str | None = None
    quote: str | None = None
    encoding: str | None = None
    decimal: str | None = None
    units_row: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.units_row, bool):
            raise ValueError("units_row is True or False")
        try:
            self.format(1)  # checks the fields
        except SpecError as error:
            raise ValueError(str(error)) from None

    def format(self, columns: int) -> CsvFormat | None:
        """The reader's format for a file of `columns` columns (None: all
        defaults): in a file of one column, no value is written as "NA",
        since an empty line raises."""
        made = CsvFormat(delimiter=self.delimiter, quote=self.quote, encoding=self.encoding, decimal=self.decimal,
                         skip_after_header=1 if self.units_row else None, missing="NA" if columns == 1 else None)
        return made if made.to_json() else None


# --- temporary files and their locks (section 12.1) -------------------------------


_PART = re.compile(r"\..+\.[0-9a-f]{12}\.part")


def is_temporary(name: str | os.PathLike[str]) -> bool:
    """Whether `name` (a file name, or a path, whose last part is looked at)
    is one of the files seriessource writes on the way to another and
    removes once it is done: a writer's `.<name>.seriessource-tmp` and its
    `.lock`, and the `.<name>.<12 hex digits>.part` a spec, a bundle or a
    JSON document is written to before it is renamed into place. A folder
    being watched for recordings should pass over them."""
    base = os.path.basename(os.fspath(name))
    if base.endswith(".lock"):
        base = base[:-len(".lock")]
    return (base.startswith(".") and base.endswith(_TEMPORARY) and len(base) > 1 + len(_TEMPORARY)) or (
        _PART.fullmatch(base) is not None)


def _lock(path: str) -> Any:
    from filelock import FileLock

    return FileLock(path)


def _clean(folder: str) -> None:
    """Removes the temporary files of writers that crashed: those whose lock
    can be taken. A writer still running holds its lock, so is left alone."""
    from filelock import Timeout

    try:
        names = os.listdir(folder)
    except OSError:
        return
    for name in names:
        if not (name.startswith(".") and name.endswith(_TEMPORARY)):
            continue
        path = os.path.join(folder, name)
        lock = _lock(path + ".lock")
        try:
            lock.acquire(timeout=0)
        except Timeout:
            continue
        try:
            if os.path.exists(path):
                os.unlink(path)
            _unlink(path + ".lock")
        finally:
            lock.release()


def _unlink(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


class _Temporary:
    """`.<name>.seriessource-tmp` beside `final`, under its lock."""

    def __init__(self, final: str) -> None:
        from filelock import Timeout

        folder, name = os.path.split(final)
        self.final = final
        self.path = os.path.join(folder, "." + name + _TEMPORARY)
        self.lock = _lock(self.path + ".lock")
        try:
            self.lock.acquire(timeout=0)
        except Timeout:
            raise FileExistsError(f"another writer is writing {final}") from None
        _unlink(self.path)  # a crashed writer's: its lock was free

    def done(self, rename: bool) -> None:
        try:
            if rename:
                os.replace(self.path, self.final)
            else:
                _unlink(self.path)
            _unlink(self.path + ".lock")
        finally:
            self.lock.release()


# --- tables ---------------------------------------------------------------------------


class _TableState:
    """A table being written: its columns, which carry status, the range of
    its current part's x if it has one, and how far the run has got (for
    each file's range, the order of x and rollover)."""

    def __init__(self, table: Table, status: tuple[str, ...], x_range: Range | None) -> None:
        self.table = table
        self.status = status
        self.begin(x_range)
        self.run_rows = 0
        self.last: Any = None  # the last stored x written, for the order of x

    def begin(self, x_range: Range | None) -> None:
        """Begins a part, its x the range `x_range`, or stored if None."""
        self.x_range = x_range
        self.resolved: RangeX | None = None if x_range is None else resolve_range(
            x_range, self.table.x_column, f"table {self.table.name!r}")

    @property
    def written(self) -> list[str]:
        """The columns written in the current part: all but a range x."""
        return [name for name in self.table.columns.names() if self.x_range is None or name != self.table.x]

    @property
    def name(self) -> str:
        return self.table.name

    @property
    def columns(self) -> Columns:
        return self.table.columns

    def seconds(self) -> Fraction | None:
        """Seconds in one unit of its x, for rollover by time: 1 for
        datetime (since 1970), the unit's for a number in a time unit;
        None when its x is not time."""
        column = self.table.x_column
        if column is None:
            return None
        if column.dtype == "datetime":
            return Fraction(1)
        if column.dtype in NUMBER_TYPES and column.unit in SECONDS:
            return SECONDS[column.unit]
        return None


# --- HDF5 ----------------------------------------------------------------------------


class _Hdf5Column:
    """One dataset, written a block at a time and hashed on the way."""

    def __init__(self, group: Any, name: str, column: Column | None, options: Hdf5Options) -> None:
        self.group, self.name, self.column, self.options = group, name, column, options
        self.dataset: Any = None
        self.pending: list[np.ndarray] = []
        self.pending_rows = 0
        self.rows = 0
        self.blocks: list[Block] = []

    @property
    def length(self) -> int:
        """The rows given it so far, written or not."""
        return self.rows + self.pending_rows

    def tail(self) -> Block | None:
        """The block of the rows given since the last whole block: the last
        block of a check of an extent ending here (section 6.1)."""
        if not self.pending_rows:
            return None
        data = self.pending[0] if len(self.pending) == 1 else np.concatenate(self.pending)
        return Block(self.pending_rows, hash_values(data))

    def _create(self, stored: np.dtype) -> None:
        h5py = _h5py()
        dtype = h5py.string_dtype("utf-8") if stored.kind == "O" else stored
        extra = {}
        if self.options.compression == "gzip":
            extra = {"compression": "gzip", "compression_opts": self.options.level, "shuffle": True}
        self.dataset = self.group.create_dataset(self.name, shape=(0,), maxshape=(None,), chunks=(BLOCK_ROWS,),
                                                 dtype=dtype, **extra)
        self.stored = np.dtype(stored)

    def push(self, values: np.ndarray, where: str) -> None:
        if self.dataset is None:
            self._create(values.dtype)
        elif values.dtype != self.stored:
            narrowed = values.astype(self.stored)
            if not np.array_equal(narrowed.astype(values.dtype), values, equal_nan=True):
                raise ValueError(f"{where}: column {self.name!r} is stored as {self.stored} (as its first rows were "
                                 f"given), and these {values.dtype} values do not fit it exactly")
            values = narrowed
        self.pending.append(values)
        self.pending_rows += len(values)
        while self.pending_rows >= BLOCK_ROWS:
            self._flush(BLOCK_ROWS)

    def _flush(self, rows: int) -> None:
        data = self.pending[0] if len(self.pending) == 1 else np.concatenate(self.pending)
        block, rest = data[:rows], data[rows:]
        self.dataset.resize((self.rows + rows,))
        self.dataset[self.rows:self.rows + rows] = block
        self.blocks.append(Block(rows, hash_values(block)))
        self.rows += rows
        self.pending = [rest] if len(rest) else []
        self.pending_rows = len(rest)

    def finish(self, empty: np.dtype) -> tuple[tuple[int, int], BlockCheck]:
        if self.dataset is None:
            self._create(empty)
        if self.pending_rows:
            self._flush(self.pending_rows)
        return (0, self.rows), BlockCheck(type_name(self.stored), 0, tuple(self.blocks))


def _hdf5_stored(values: np.ndarray, column: Column | None, where: str) -> np.ndarray:
    """A normal-form array as its HDF5 dataset holds it (section 7.1)."""
    if column is not None and column.dtype == "datetime":
        return values.view(np.int64)  # NaT is the int64 minimum
    if column is not None and column.dtype == "date":
        days = values.view(np.int64)
        known = ~np.isnat(values)
        low, high = np.iinfo(np.int32).min, np.iinfo(np.int32).max
        if ((days <= low) | (days > high))[known].any():
            raise ValueError(f"{where}: a date too far from 1970 for 32-bit days")
        return np.where(known, days, low).astype(np.int32)
    if values.dtype.kind == "O":
        out = np.empty(len(values), dtype=object)
        nullable = column is not None and column.is_nullable
        for row, text in enumerate(values.tolist()):
            if text is None:
                out[row] = ""
                continue
            if text == "" and nullable:
                raise ValueError(f"{where}, row {row}: empty text in nullable column {column.name!r}: in HDF5 an "
                                 "empty string is no value in a nullable column, so it would read back as None")
            if "\x00" in text:
                raise ValueError(f"{where}, row {row}: text holding a NUL character, which HDF5 strings cannot")
            out[row] = text
        return out
    return values


def _empty_type(column: Column | None) -> np.dtype:
    """What a dataset given no rows holds."""
    if column is None:
        return np.dtype(np.int64)
    dtype, nullable = column.dtype, column.is_nullable
    if dtype == "double":
        return np.dtype(np.float64)
    if dtype in ("integer", "natural", "category", "boolean"):
        if nullable:
            return np.dtype(np.float64)
        return np.dtype(np.uint8) if dtype == "boolean" else np.dtype(np.int64)
    if dtype == "datetime":
        return np.dtype(np.int64)
    if dtype == "date":
        return np.dtype(np.int32)
    return np.dtype(object)


def _within(check: BlockCheck, rows: tuple[int, int], tail: Block | None) -> BlockCheck:
    """The check of a dataset's rows `rows`, given the check of the whole
    dataset and `tail`, the block ending where they end if that is not a
    whole block: every block they overlap, the last ending with them."""
    first, whole = rows[0] // BLOCK_ROWS, rows[1] // BLOCK_ROWS
    return BlockCheck(check.dtype, first, (*check.blocks[first:whole], *([tail] if tail is not None else [])))


def _check_of(values: np.ndarray) -> BlockCheck:
    """The check of 1-D `values` (a 2-D array's in C order), whole."""
    return BlockCheck(type_name(values.dtype), 0, tuple(
        Block(len(values[start:start + BLOCK_ROWS]), hash_values(values[start:start + BLOCK_ROWS]))
        for start in range(0, len(values), BLOCK_ROWS)))


class _Hdf5File:
    """One HDF5 file: a dataset per column, `/<table>/<column>`, and its
    status codes at `/<table>/<column>.status`. Each part of a table is an
    extent of those datasets."""

    def __init__(self, final: str, options: Hdf5Options) -> None:
        h5py = _h5py()
        self.final = final
        self.options = options
        self.temporary = _Temporary(final)
        try:
            self.file = h5py.File(self.temporary.path, "w")
        except BaseException:
            self.temporary.done(False)
            raise
        self.columns: dict[tuple[str, str, str], _Hdf5Column] = {}
        self.rows: dict[str, int] = {}
        # For each table, its parts ended so far (x range, row count, and
        # each dataset's extent and last block), and where its rows and
        # datasets stood when its current part began.
        self.ended: dict[str, list[tuple[Range | None, int, dict[tuple[str, str], tuple[tuple[int, int], Block | None]]]]] = {}
        self.begun: dict[str, tuple[int, dict[tuple[str, str], int]]] = {}

    def _column(self, state: _TableState, kind: str, name: str) -> _Hdf5Column:
        key = (state.name, kind, name)
        if key not in self.columns:
            group = self.file.require_group(state.name)
            column = state.columns[name] if kind == "arrays" else None
            self.columns[key] = _Hdf5Column(group, name if kind == "arrays" else name + ".status", column,
                                            self.options)
        return self.columns[key]

    def write(self, state: _TableState, arrays: Mapping[str, np.ndarray], status: Mapping[str, np.ndarray],
              where: str) -> None:
        for name in state.written:
            self._column(state, "arrays", name).push(_hdf5_stored(arrays[name], state.columns[name], where), where)
        for name in state.status:
            self._column(state, "status", name).push(status[name], where)
        self.rows[state.name] = self.rows.get(state.name, 0) + len(next(iter(arrays.values())))

    def part_rows(self, state: _TableState) -> int:
        """The rows of the table's current part."""
        return self.rows.get(state.name, 0) - self.begun.get(state.name, (0, {}))[0]

    def _current(self, state: _TableState) -> tuple[Range | None, int, dict[tuple[str, str], tuple[tuple[int, int], Block | None]]]:
        """The table's current part: its x range, rows, and each dataset's extent and last block."""
        begun = self.begun.get(state.name, (0, {}))[1]
        extents = {}
        for kind, names in (("arrays", state.written), ("status", state.status)):
            for name in names:
                column = self._column(state, kind, name)
                extents[kind, name] = ((begun.get((kind, name), 0), column.length), column.tail())
        return state.x_range, self.part_rows(state), extents

    def end_part(self, state: _TableState) -> None:
        """Ends the table's current part; the next begins where its datasets stand."""
        self.ended.setdefault(state.name, []).append(self._current(state))
        self.begun[state.name] = (self.rows.get(state.name, 0), {
            (kind, name): column.length for (table, kind, name), column in self.columns.items() if table == state.name})

    def parts(self, states: list[_TableState]) -> dict[str, list[tuple[Part, Range | None]]]:
        """Each table's parts (unplaced), each with its x range, its data written."""
        out = {}
        path = Path(self.final)
        for state in states:
            parts = self.ended.get(state.name, [])
            current = self._current(state)
            if current[1] or not parts:  # a last part begun but given no rows is no part
                parts = [*parts, current]
            checks = {(kind, name): column.finish(_empty_type(column.column))[1]
                      for (table, kind, name), column in self.columns.items() if table == state.name}
            made = []
            for x_range, count, extents in parts:
                arrays: dict[str, Hdf5] = {}
                status: dict[str, Hdf5] = {}
                for (kind, name), (rows, tail) in extents.items():
                    column = self.columns[state.name, kind, name]
                    (arrays if kind == "arrays" else status)[name] = Hdf5(
                        path, f"/{state.name}/{column.name}", rows=rows, check=_within(checks[kind, name], rows, tail))
                made.append((Part(arrays, status=status or None, row_count=count), x_range))
            out[state.name] = made
        return out

    def write_image(self, name: str, values: np.ndarray, axes: Mapping[str, np.ndarray]) -> tuple[Array2D, dict]:
        """Writes an image's values whole as `/<name>/values`, and each axis's
        coordinates given as numpy as `/<name>/<rowAxis or columnAxis>`,
        hashing them on the way: the checked specs that read them."""
        extra: dict[str, Any] = {"chunks": True}
        if self.options.compression == "gzip":
            extra.update(compression="gzip", compression_opts=self.options.level, shuffle=True)
        group = self.file.create_group(name)
        group.create_dataset("values", data=values, **extra)
        path = Path(self.final)
        array = Array2D.hdf5(path, f"/{name}/values", shape=values.shape, check=_check_of(values.reshape(-1)))
        written = {}
        for key, coordinates in axes.items():
            stored = coordinates.view(np.int64) if coordinates.dtype.kind == "M" else coordinates
            group.create_dataset(key, data=stored, **extra)
            written[key] = Hdf5(path, f"/{name}/{key}", rows=(0, len(stored)), check=_check_of(stored))
        return array, written

    def finish(self, spec: RecordingSpec) -> None:
        """Stores the spec inside, closes the file and renames it into place."""
        h5py = _h5py()
        text = write_json(spec.to_json(base=os.path.dirname(self.final), self_path=self.final)).decode("utf-8")
        self.file.create_dataset(SPEC_DATASET, data=text, dtype=h5py.string_dtype("utf-8"))
        self.file.close()
        self.temporary.done(True)

    def discard(self) -> None:
        try:
            self.file.close()
        finally:
            self.temporary.done(False)


# --- CSV -------------------------------------------------------------------------------


def _quoted(text: str, quote: str) -> str:
    return quote + text.replace(quote, quote + quote) + quote


def _needs_quotes(text: str, fmt: dict[str, Any]) -> bool:
    return text == "" or text == fmt["missing"] or fmt["delimiter"] in text or fmt["quote"] in text or \
        "\n" in text or "\r" in text


def _cells(values: np.ndarray, column: Column | None, fmt: dict[str, Any]) -> list[str]:
    """A normal-form array as CSV cells, each reading back exactly (section
    12.4); no value as the format's missing text, unquoted."""
    missing = fmt["missing"]
    dtype = values.dtype
    if dtype.kind == "f":
        if column is not None and column.dtype == "double":
            cells = [repr(v) for v in values.tolist()]  # float32 widened: the shortest text of the float64
            if fmt["decimal"] == ",":
                cells = [cell.replace(".", ",") for cell in cells]
        elif column is not None and column.dtype == "boolean":
            cells = ["true" if v == 1 else "false" for v in values.tolist()]
        else:
            cells = [str(int(v)) if v == v else "" for v in values.tolist()]
        mask = np.isnan(values)
        if mask.any():
            for row in np.flatnonzero(mask).tolist():
                cells[row] = missing
        return cells
    if dtype.kind in "iu":
        if column is not None and column.dtype == "boolean":
            return ["true" if v else "false" for v in values.tolist()]
        return [str(v) for v in values.tolist()]
    if dtype.kind == "M":
        unit = np.datetime_data(dtype)[0]
        texts = np.datetime_as_string(values, unit=unit).tolist()
        mask = np.isnat(values).tolist()
        if unit == "D":
            return [missing if gone else text for text, gone in zip(texts, mask)]
        # Nine decimal places, less the zeros the value does not need; Z.
        return [missing if gone else text.rstrip("0").rstrip(".") + "Z" for text, gone in zip(texts, mask)]
    quote = fmt["quote"]
    return [missing if text is None else (_quoted(text, quote) if _needs_quotes(text, fmt) else text)
            for text in values.tolist()]


class _CsvFile:
    """One CSV of one table: a header (and a row of units), then records,
    each block of 65,536 hashed as it is written; its spec beside it."""

    def __init__(self, final: str, state: _TableState, options: CsvOptions) -> None:
        self.final = final
        self.state = state
        self.names = state.written + [name + ".status" for name in state.status]
        self.format = options.format(len(self.names))
        self.fmt = (self.format or CsvFormat()).resolved()
        self.encoding = self.fmt["encoding"]
        lines = [self._line(self.names, "a column name")]
        if options.units_row:
            units = [state.columns[name].unit or "" for name in state.written] + [""] * len(state.status)
            for unit in units:
                if "\n" in unit or "\r" in unit:
                    raise ValueError(f"a unit holding a line end cannot be written in a CSV's row of units: {unit!r}")
            lines.append(self._line(units, "a unit"))
        header = "".join(line + "\n" for line in lines).encode(self.encoding)
        self.temporary = _Temporary(final)
        try:
            self.handle = open(self.temporary.path, "wb")
            self.handle.write(header)
        except BaseException:
            self.temporary.done(False)
            raise
        self.header = hashlib.sha256(header).hexdigest()
        self.first_start = self.end = len(header)
        self.blocks: list[CsvBlock] = []
        self.pending: list[list[np.ndarray]] = []
        self.pending_rows = 0
        self.rows = 0

    def _line(self, cells: list[str], what: str) -> str:
        for cell in cells:
            self._encodable(cell, what)
        return self.fmt["delimiter"].join(_quoted(c, self.fmt["quote"]) if c and _needs_quotes(c, self.fmt) else c
                                          for c in cells)

    def _encodable(self, text: str, what: str) -> None:
        try:
            text.encode(self.encoding)
        except UnicodeEncodeError:
            raise ValueError(f"{what} {text!r} cannot be written in {self.encoding}") from None

    def write(self, state: _TableState, arrays: Mapping[str, np.ndarray], status: Mapping[str, np.ndarray],
              where: str) -> None:
        columns = [arrays[name] for name in state.written] + [status[name] for name in state.status]
        self.pending.append(columns)
        self.pending_rows += len(columns[0])
        while self.pending_rows >= BLOCK_ROWS:
            self._flush(BLOCK_ROWS, where)

    def _flush(self, rows: int, where: str) -> None:
        if len(self.pending) == 1:
            data = self.pending[0]
        else:
            data = [np.concatenate(parts) for parts in zip(*self.pending)]
        block, rest = [a[:rows] for a in data], [a[rows:] for a in data]
        state = self.state
        described = [state.columns[name] for name in state.written] + [None] * len(state.status)
        cells = [_cells(values, column, self.fmt) for values, column in zip(block, described)]
        delimiter = self.fmt["delimiter"]
        text = "".join(delimiter.join(record) + "\n" for record in zip(*cells))
        try:
            data_bytes = text.encode(self.encoding)
        except UnicodeEncodeError as error:
            raise ValueError(f"{where}: {text[error.start:error.end]!r} cannot be written in {self.encoding}") from None
        self.handle.write(data_bytes)
        self.end += len(data_bytes)
        self.blocks.append(CsvBlock(rows, self.end, hashlib.sha256(data_bytes).hexdigest()))
        self.rows += rows
        self.pending = [rest] if len(rest[0]) else []
        self.pending_rows = len(rest[0])

    def parts(self, states: list[_TableState]) -> dict[str, list[tuple[Part, Range | None]]]:
        if self.pending_rows:
            self._flush(self.pending_rows, self.final)
        check = CsvCheck(0, self.first_start, self.header, tuple(self.blocks))
        extent = (self.first_start, self.end)
        path = Path(self.final)

        def column(name: str) -> Csv:
            return Csv(path, name, format=self.format, byte_range=extent, check=check)

        state = self.state
        part = Part({name: column(name) for name in state.written},
                    status={name: column(name + ".status") for name in state.status} or None, row_count=self.rows)
        return {state.name: [(part, state.x_range)]}

    def finish(self, spec: RecordingSpec) -> None:
        """Renames the CSV into place, then writes its spec beside it: so a
        template that finds the spec finds the data whole."""
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.handle.close()
        self.temporary.done(True)
        spec.save(_spec_path(self.final), overwrite=True)  # the writer refused it before writing, unless told

    def discard(self) -> None:
        try:
            self.handle.close()
        finally:
            self.temporary.done(False)


def _spec_path(csv: str) -> str:
    return os.path.splitext(csv)[0] + ".ssrec"


# --- the writer ---------------------------------------------------------------------


class RecordingWriter:
    """Writes arrays to an HDF5 file (its spec inside) or a CSV (its spec
    beside it, as an .ssrec), and gives back the checked `RecordingSpec`
    that reads them as `out.spec` once closed (section 12).

    ```python
    with ss.RecordingWriter("run.h5") as out:
        out.table("t", columns=[ss.Column("x", "double")], step="1 ms", start="2026-12-18T09:00:00Z")
        out.write("t", {"x": xs})
    spec = out.spec
    ```

    `rollover` (`ss.EveryRows(n)` or `ss.Every("1 h")`) writes a series of
    files into a folder, named by `name` (`"{stem}-{n:06d}"`, numbered on
    from the highest already there), each finished and holding its own spec
    before the next begins; `out.template` reads them all. `status_codes`
    say what status codes mean (default `ss.VALID_ABSENT`); `hdf5` and
    `csv` how files are written; `sign`, callables each given the spec's
    `signing_digest()` and returning a signature for it.
    """

    def __init__(self, path: str | os.PathLike[str], *, format: str | None = None, rollover: Any = None,
                 name: str | None = None, id: str | None = None, title: str | None = None,
                 provenance: Mapping[str, Any] | None = None, status_codes: Iterable[StatusCode] | None = None,
                 hdf5: Hdf5Options | None = None, csv: CsvOptions | None = None,
                 sign: Iterable[Callable[[bytes], Mapping[str, Any]]] | None = None,
                 overwrite: bool = False) -> None:
        path = os.path.abspath(os.fspath(path))
        # With rollover, a path not named as a file of ours is the folder
        # the files go in; without, the path is the file.
        folder_given = rollover is not None and \
            os.path.splitext(path)[1].lower() not in (*HDF5_EXTENSIONS, ".csv") or os.path.isdir(path)
        if rollover is not None and not isinstance(rollover, (EveryRows, Every)):
            raise TypeError("rollover is ss.EveryRows(n) or ss.Every(\"1 h\")")
        if folder_given:
            if rollover is None:
                raise ValueError(f"{path} is a folder: a writer writes a folder of files with rollover=, else one "
                                 "file (\"run.h5\" or \"run.csv\")")
            self.folder, stem, extension = path, os.path.basename(path), None
        else:
            self.folder = os.path.dirname(path)
            stem, extension = os.path.splitext(os.path.basename(path))
        if format is None:
            if extension is None or extension.lower() in HDF5_EXTENSIONS:
                format = "hdf5"
            elif extension.lower() == ".csv":
                format = "csv"
            else:
                raise ValueError(f"{path}: a writer writes .h5 or .hdf5 (HDF5) or .csv files; give format= for a "
                                 "folder, or name the file so")
        if format not in ("hdf5", "csv"):
            raise ValueError(f"format is \"hdf5\" or \"csv\", not {format!r}")
        wanted = HDF5_EXTENSIONS if format == "hdf5" else (".csv",)
        if extension is not None and extension.lower() not in wanted:
            raise ValueError(f"{path}: {format} files are named {' or '.join(wanted)}, so that ss.load and templates "
                             "can tell them")
        self.format = format
        self.extension = extension or wanted[0]
        if hdf5 is not None and not isinstance(hdf5, Hdf5Options):
            raise TypeError("hdf5 is ss.Hdf5Options(...)")
        if csv is not None and not isinstance(csv, CsvOptions):
            raise TypeError("csv is ss.CsvOptions(...)")
        if (hdf5 is not None and format != "hdf5") or (csv is not None and format != "csv"):
            raise ValueError(f"this writer writes {format}: its options are {format}=")
        self.hdf5 = hdf5 or Hdf5Options()
        self.csv = csv or CsvOptions()
        if format == "hdf5":
            _h5py()  # needs the extra: explode now, not after the data is gathered
        self.rollover = rollover
        if rollover is None:
            if name is not None:
                raise ValueError("name= numbers the files of a writer with rollover=")
            self.final = path
            self.overwrite = overwrite
            self._refuse_existing()
        else:
            if overwrite is not False:
                raise ValueError("overwrite= is for a writer of one file: one with rollover= numbers its files "
                                 "onward and never overwrites one")
            self.overwrite = False
            self.name = "{stem}-{n:06d}" if name is None else name
            self.stem = stem
            self._name_pattern()
        self.id = _default_id(stem) if id is None else id
        check_id(self.id, "a recording")
        self.title, self.provenance = title, provenance
        self.status_codes = tuple(status_codes) if status_codes is not None else None
        if self.status_codes is not None and not all(isinstance(c, StatusCode) for c in self.status_codes):
            raise SpecError("status_codes are ss.StatusCode")
        self.signers = tuple(sign or ())
        if not all(callable(s) for s in self.signers):
            raise TypeError("sign is a list of callables, each given the 32 bytes to sign")
        self._tables: dict[str, _TableState] = {}
        self._images: dict[str, Image] = {}
        self._file: _Hdf5File | _CsvFile | None = None
        self._file_period: int | None = None
        self._file_rows = 0
        self._file_specs: list[tuple[str, RecordingSpec]] = []  # where each file's spec is, and the spec
        self._spec: RecordingSpec | None = None
        self._closed = False
        os.makedirs(self.folder, exist_ok=True)
        _clean(self.folder)
        if rollover is not None:
            self._n = self._next_number()

    # -- names of rolled files (section 12.5)

    def _name_pattern(self) -> None:
        """Checks `name`, and makes the regex that finds the numbers of files
        already there and the glob a template reads them by."""
        regex, glob, numbers = "", "", 0
        for text, field, spec, conversion in string.Formatter().parse(self.name):
            literal = text + (self.stem if field == "stem" else "")
            if "*" in literal or "?" in literal:
                raise ValueError(f"the names of rolled files hold no * or ?, which a template's glob reads as "
                                 f"wildcards: {self.name!r} with stem {self.stem!r}")
            regex += re.escape(literal)
            glob += literal
            if field == "n":
                if conversion or not re.fullmatch(r"(0?[0-9]+)?d?", spec or ""):
                    raise ValueError(f"name numbers files in decimal, such as {{n}} or {{n:06d}}, not {{n:{spec}}}")
                regex += r"(\d+)"
                glob += "*"
                numbers += 1
            elif field not in (None, "stem") or (field == "stem" and (spec or conversion)):
                raise ValueError(f"name holds {{n}} and {{stem}} only (\"rig-{{n:06d}}\"), not {{{field}}}")
        if numbers != 1:
            raise ValueError(f"name numbers each file with {{n}}, once: {self.name!r}")
        made = self._file_name(0)
        if made.startswith(".") or "/" in made or os.sep in made:
            raise ValueError(f"name makes names of files in the folder, not starting with '.': {self.name!r}")
        self._regex = re.compile(regex + re.escape(self.extension))
        self._glob = glob + (self.extension if self.format == "hdf5" else ".ssrec")

    def _file_name(self, n: int) -> str:
        return self.name.format(n=n, stem=getattr(self, "stem", "")) + self.extension

    def _next_number(self) -> int:
        highest = -1
        for name in os.listdir(self.folder):
            match = self._regex.fullmatch(name)
            if match:
                highest = max(highest, int(match.group(1)))
        return highest + 1

    # -- tables

    def table(self, name: str, *, columns: Iterable[Column], x: str | None = None, step: Any = None,
              start: Any = None, gap_over: Any = None, status: Iterable[str] = ()) -> None:
        """Declares a table: its columns, its x, and which columns carry
        status codes (`status`). `x` names its x column. Without `step`, that
        is one of `columns`, whose values are written. With `step=` and
        `start=`, x is evenly spaced and nothing is written for it (section
        7.7, the helpers' rule): one of `columns` if `x` names one, its
        range read as that column; else a column is added, named `x` (by
        default the period of a calendar step, else "time"), its type as the
        step and start make it. Without either, rows only. Each file written
        gets its own range, going on from the rows before it."""
        self._check_open()
        if name in self._tables:
            raise SpecError(f"table {name!r} is declared twice")
        columns = list(columns)
        x_range = None
        if step is not None:
            x = x or _default_name(step)
            declared = {c.name: c for c in columns}
            made, x_range = x_range_of(step, start, column=declared.get(x), name=x)
            if x not in declared:
                columns.insert(0, made)
        elif start is not None:
            raise ValueError(f"table {name!r}: start= is the first x of evenly spaced rows: give it with step=")
        elif x is not None and not isinstance(x, str):
            raise SpecError(f"table {name!r}: x is a column's name, or None, not {type(x).__name__}")
        table = Table(name, columns=columns, x=x, gap_over=gap_over)
        status = tuple(status)
        if isinstance(status, str) or not all(isinstance(s, str) for s in status):
            raise SpecError("status lists the names of columns that carry status codes")
        for key in status:
            if key not in table.columns.names():
                raise SpecError(f"table {name!r}: status names {key!r}, which is not one of its columns")
            if key == table.x:
                raise SpecError(f"table {name!r}: the x column {key!r} has no status")
        if len(set(status)) != len(status):
            raise SpecError(f"table {name!r} names a status column twice")
        names = set(table.columns.names()) | {s + ".status" for s in status}
        if len(names) != len(table.columns) + len(status):
            raise SpecError(f"table {name!r}: a column named \"<column>.status\" would be the status of another")
        taken = {c for t in self._tables.values() for c in t.columns.names()}
        if taken & set(table.columns.names()):
            raise SpecError(f"column names are unique across a recording: {sorted(taken & set(table.columns.names()))}")
        if {name, *table.columns.names()} & set(self._images):
            raise SpecError(f"table {name!r}: an image is already called {sorted({name, *table.columns.names()} & set(self._images))[0]!r}; "
                            "table, column and image names are unique across a recording")
        if self.format == "hdf5":
            for text in [name, *names]:
                if "/" in text or text in (".", ".."):
                    raise SpecError(f"{text!r} cannot name an HDF5 group or dataset (no '/', not '.' or '..')")
            if name == SPEC_DATASET:
                raise SpecError(f"a table may not be named {SPEC_DATASET!r}: the spec is stored there")
        if self._tables and (self.format == "csv" or self.rollover is not None):
            raise ValueError("a CSV holds one table, and a writer with rollover writes one table: write the others "
                             "with another writer")
        state = _TableState(table, status, x_range)
        if isinstance(self.rollover, Every) and state.seconds() is None:
            raise ValueError(f"table {name!r}: rollover=ss.Every cuts files at row times, so the table's x is a "
                             "datetime, or numbers in a time unit (s, ms...); use ss.EveryRows for others")
        if status:
            codes = self._codes()
            if not any(c.meaning == "valid" for c in codes):
                raise SpecError("rows written without status get the first code meaning valid: these status codes "
                                "have none")
        self._tables[name] = state

    def part(self, table: str, *, step: Any = None, start: Any = None) -> None:
        """Ends `table`'s current part, which has rows, and begins its next:
        its x evenly spaced, `step=` and `start=` read as the table's x
        column (as `table()` reads them), or, left out, stored x written with
        its rows (section 7.3). A plot breaks the line between two parts
        unless the second runs straight on from the first. Parts are written
        to one HDF5 file: a CSV writer or one with rollover raises."""
        self._check_open()
        try:
            state = self._tables[table]
        except KeyError:
            raise ValueError(f"no table {table!r} is declared: out.table({table!r}, ...) first") from None
        where = f"table {table!r}"
        if self.format != "hdf5" or self.rollover is not None:
            raise ValueError(f"{where}: parts are written to one HDF5 file, not with a CSV writer or rollover=")
        if state.table.x is None and (step is not None or start is not None):
            raise ValueError(f"{where} has no x column, so a part has no x range")
        if step is None and start is not None:
            raise ValueError(f"{where}: start= is the first x of evenly spaced rows: give it with step=")
        if self._file is None or not self._file.part_rows(state):
            raise ValueError(f"{where}: its current part has no rows; write them before beginning the next part")
        x = None
        if step is not None:
            _, x = x_range_of(step, start, column=state.table.x_column)
            resolve_range(x, state.table.x_column, where)  # raises before the part is ended
        self._file.end_part(state)
        state.begin(x)

    # -- images (section 12.7)

    def image(self, name: str, values: Any, *, dtype: str | None = None, unit: str | None = None,
              label: str | None = None, description: str | None = None, categories: Mapping[int, str] | None = None,
              row_axis: ImageAxis | None = None, column_axis: ImageAxis | None = None) -> None:
        """Writes an image whole: `values`, a 2-D numpy array, as the dataset
        `/<name>/values`, and an axis's `centres=` or `edges=` given as a
        numpy array as `/<name>/rowAxis` or `/<name>/columnAxis` (an
        `ss.Range`, or a level-1 array of another file, is kept as it is).
        `dtype` is double (the default for float values, stored as given),
        integer, natural, boolean or category (with `categories`): integer
        and boolean values without `dtype` raise rather than be guessed. An
        image is written to one HDF5 file: a CSV writer or one with
        rollover raises."""
        self._check_open()
        if self.format != "hdf5" or self.rollover is not None:
            raise ValueError("an image is written to one HDF5 file: not with a CSV writer or rollover=")
        where = f"image {name!r}"
        if not isinstance(name, str) or not name:
            raise SpecError("an image has a name")
        if "/" in name or name in (".", "..", SPEC_DATASET):
            raise SpecError(f"{name!r} cannot name an image's HDF5 group (no '/', not '.', '..' or {SPEC_DATASET!r})")
        taken = set(self._tables) | {c for t in self._tables.values() for c in t.columns.names()}
        if name in self._images:
            raise SpecError(f"{where} is written once: a second image() of one name")
        if name in taken:
            raise SpecError(f"{where}: a table or column is already called {name!r}; table, column and image names are "
                            "unique across a recording")
        if isinstance(values, np.ma.MaskedArray):
            raise ValueError(f"{where} is a masked array: fill it with NaN (values.filled(np.nan)) for a double image")
        values = np.asarray(values)
        if values.ndim != 2:
            raise ValueError(f"{where}: values are a 2-D array, not {values.ndim}-D")
        if dtype is None:
            if values.dtype.kind != "f":
                raise ValueError(f"{where} holds {values.dtype}: give dtype= (\"integer\", \"natural\", \"boolean\" or "
                                 "\"category\"; \"double\" to store whole numbers as float64)")
            dtype = "double"
        axes = {"row_axis": row_axis, "column_axis": column_axis}
        for key, axis in axes.items():
            if axis is not None and not isinstance(axis, ImageAxis):
                raise SpecError(f"{where}: {key} is an ss.ImageAxis, not {type(axis).__name__}")
        # Everything but the files, checked before anything is written.
        probe = {key: _probe_axis(axis, f"/{name}/{_AXIS_KEYS[key]}") for key, axis in axes.items()}
        shape = values.shape if values.size else None
        Image(name, Array2D.npy("probe.npy", shape=shape), dtype=dtype, unit=unit, label=label, description=description, categories=categories, **probe)
        if not values.size:
            raise ValueError(f"{where} is {values.shape[0]} × {values.shape[1]}: an image has at least one cell")
        stored = self._image_values(values, dtype, categories, where)
        if self._file is None:
            self._open(None, {}, 0)
        memory = {_AXIS_KEYS[key]: axis.coordinates for key, axis in axes.items()
                  if axis is not None and isinstance(axis.coordinates, np.ndarray)}
        try:
            array, written = self._file.write_image(name, stored, memory)
        except BaseException:
            self._abandon()
            raise
        made = {}
        for key, axis in axes.items():
            if axis is not None and _AXIS_KEYS[key] in written:
                axis = replace(axis, **{axis.stored_as: written[_AXIS_KEYS[key]]})
            made[key] = axis
        self._images[name] = Image(name, array, dtype=dtype, unit=unit, label=label, description=description, categories=categories, **made)

    def _image_values(self, values: np.ndarray, dtype: str, categories: Mapping[int, str] | None,
                      where: str) -> np.ndarray:
        """An image's values as stored: a column's normal form (12.1), cell by
        cell; a double image as given (float32 only if given float32)."""
        try:
            flat = normal(values.reshape(-1), dtype, False, where, where,
                          categories=None if categories is None else dict(categories))
        except (ValueError, TypeError) as error:
            columns = values.shape[1]
            text = re.sub(r"row (\d+)", lambda m: "row {}, column {}".format(*divmod(int(m.group(1)), columns)),
                          str(error))
            raise type(error)(text) from None
        return np.ascontiguousarray(flat.reshape(values.shape))

    def _codes(self) -> tuple[StatusCode, ...]:
        return self.status_codes if self.status_codes is not None else VALID_ABSENT

    def _valid(self) -> int:
        return next(c.code for c in self._codes() if c.meaning == "valid")

    # -- writing

    def write(self, table: str, values: Mapping[str, Any], *, status: Mapping[str, Any] | None = None) -> None:
        """Writes rows: `values` maps every column of `table` (but a range
        x) to its values, all of one length; `status` (optional) maps
        columns declared with status to their codes. Rows without status get
        the valid code."""
        self._check_open()
        try:
            state = self._tables[table]
        except KeyError:
            raise ValueError(f"no table {table!r} is declared: out.table({table!r}, ...) first") from None
        where = f"table {table!r}"
        names = state.written
        if not isinstance(values, Mapping) or set(values) != set(names):
            given = set(values) if isinstance(values, Mapping) else set()
            ranged = f" (x {state.table.x!r} is a range: it is not written)" if state.x_range is not None and \
                state.table.x in given else ""
            raise ValueError(f"{where}: write gives every column, each by name: missing "
                             f"{sorted(set(names) - given)}, not columns {sorted(given - set(names))}{ranged}")
        status = dict(status or {})
        unknown = set(status) - set(state.status)
        if unknown:
            raise ValueError(f"{where}: status given for {sorted(unknown)}, not declared with status= in out.table")
        arrays = {name: as_input(values[name], f"{where}, column {name!r}") for name in names}
        codes = {name: as_input(status[name], f"{where}, status of {name!r}") for name in status}
        lengths = {len(a) for a in arrays.values()} | {len(a) for a in codes.values()}
        if len(lengths) > 1:
            raise ValueError(f"{where}: columns and status of one write have one length, not "
                             + ", ".join(f"{n} {len(a)}" for n, a in [*arrays.items(), *codes.items()]))
        rows = lengths.pop()
        for start in range(0, rows, BLOCK_ROWS):
            end = min(start + BLOCK_ROWS, rows)
            try:
                normals = {name: self._normal(state, name, arrays[name][start:end], f"{where}, column {name!r}")
                           for name in names}
                stats = {}
                for name in state.status:
                    if name in codes:
                        stats[name] = self._status(codes[name][start:end], f"{where}, status of {name!r}")
                    else:
                        stats[name] = np.full(end - start, self._valid(), dtype=np.int64)
                last = self._check_x(state, normals, f"{where}, rows from {start}")
            except Exception:
                if start:
                    # The rows before were written: a file holding part of
                    # a write is not left behind.
                    self._abandon()
                raise
            try:
                self._route(state, normals, stats, end - start, where)
            except BaseException:
                self._abandon()
                raise
            state.last = last

    def _normal(self, state: _TableState, name: str, values: np.ndarray, where: str) -> np.ndarray:
        column = state.columns[name]
        return normal(values, column.dtype, column.is_nullable, name, where, categories=column.categories,
                      strings=self.format == "csv" and column.dtype == "category" and column.categories is None)

    def _status(self, values: np.ndarray, where: str) -> np.ndarray:
        codes = normal(values, "integer", False, "status", where)
        known = np.isin(codes, [c.code for c in self._codes()])
        if not known.all():
            row = int(np.argmax(~known))
            raise ValueError(f"{where}, row {row}: {codes[row]} is not one of the status codes "
                             f"({', '.join(str(c.code) for c in self._codes())})")
        return codes

    def _check_x(self, state: _TableState, normals: Mapping[str, np.ndarray], where: str) -> Any:
        """Stored x has no NaN or infinity, and does not decrease (section
        7.2): refused now, not found when read. Gives the last x, which the
        next write must not go below."""
        x = state.table.x
        if x is None or state.x_range is not None:
            return None
        values = normals[x]
        if values.dtype.kind == "f" and not np.isfinite(values).all():
            row = int(np.argmax(~np.isfinite(values)))
            raise ValueError(f"{where}, row {row}: the x column {x!r} holds {values[row]!r}: every row of an x "
                             "column has a place")
        if values.dtype.kind == "O" or not len(values):
            return state.last
        if (values[1:] < values[:-1]).any() or (state.last is not None and values[0] < state.last):
            raise ValueError(f"{where}: the x column {x!r} decreases; it may not (equal values are allowed)")
        return values[-1]

    # -- files and rollover

    def _route(self, state: _TableState, arrays: dict[str, np.ndarray], status: dict[str, np.ndarray], rows: int,
               where: str) -> None:
        done = 0
        while done < rows:
            if self._file is None:
                self._open(state, arrays, done)
            take = rows - done
            if isinstance(self.rollover, EveryRows):
                take = min(take, self.rollover.rows - self._file_rows)
            elif isinstance(self.rollover, Every):
                take = self._in_period(state, arrays, done, rows)
            if take == 0:
                self._finish_file()
                continue
            self._file.write(state, {k: v[done:done + take] for k, v in arrays.items()},
                             {k: v[done:done + take] for k, v in status.items()}, where)
            self._file_rows += take
            state.run_rows += take
            done += take

    def _row_time(self, state: _TableState, arrays: Mapping[str, np.ndarray], row: int) -> Fraction:
        """Row `row` of this write's time, in seconds (since 1970 for a
        datetime, elapsed for a number in a time unit)."""
        scale = state.seconds()
        if state.resolved is not None:
            return state.resolved.at(state.run_rows) * scale
        value = arrays[state.table.x][row]
        if value.dtype.kind == "M":
            return Fraction(int(value.astype("datetime64[ns]").astype(np.int64)), 10**9)
        return Fraction(value.item()) * scale

    def _in_period(self, state: _TableState, arrays: Mapping[str, np.ndarray], done: int, rows: int) -> int:
        """How many rows from `done` lie before the current file's period ends."""
        period = self.rollover.seconds
        boundary = (self._file_period + 1) * period
        scale = state.seconds()
        if state.resolved is not None:
            first, step = state.resolved.at(0) * scale, state.resolved.step * scale
            last_row = math.ceil((boundary - first) / step)  # first run row at or after the boundary
            return max(0, min(rows - done, last_row - state.run_rows))
        values = arrays[state.table.x][done:rows]
        if values.dtype.kind == "M":
            threshold: Any = math.ceil(boundary * 10**9)
            values = values.view(np.int64)
        else:
            exact = boundary / scale
            if values.dtype.kind == "f":
                threshold = float(exact)
                if Fraction(threshold) < exact:
                    threshold = float(np.nextafter(threshold, np.inf))
            else:
                threshold = math.ceil(exact)
        return int(np.searchsorted(values, threshold, side="left"))

    def _open(self, state: _TableState, arrays: Mapping[str, np.ndarray], done: int) -> None:
        if self.rollover is None:
            final = self.final
            self._refuse_existing()
        else:
            final = os.path.join(self.folder, self._file_name(self._n))
            if os.path.exists(final) or (self.format == "csv" and os.path.exists(_spec_path(final))):
                raise FileExistsError(f"{final} is already there: a writer with rollover never overwrites a file")
            self._n += 1
        if isinstance(self.rollover, Every):
            self._file_period = math.floor(self._row_time(state, arrays, done) / self.rollover.seconds)
        self._file_rows = 0
        self._starts = {name: s.run_rows for name, s in self._tables.items()}
        if self.format == "hdf5":
            self._file = _Hdf5File(final, self.hdf5)
        else:
            self._file = _CsvFile(final, state, self.csv)

    def _finish_file(self) -> None:
        file, self._file = self._file, None
        try:
            states = list(self._tables.values())
            made = file.parts(states)
            tables = []
            for state in states:
                parts = []
                for part, x_range in made[state.name]:
                    if x_range is not None:  # a rolled file's rows go on from the run's rows before it
                        placed = replace(x_range, start_row=x_range.start_row + self._starts.get(state.name, 0))
                        part = replace(part, arrays={state.table.x: placed, **part.arrays})
                    parts.append(part)
                tables.append(replace(state.table, parts=parts))
            spec = self._signed(self._recording(tables))
            file.finish(spec)
        except BaseException:
            file.discard()
            raise
        self._file_specs.append((file.final if self.format == "hdf5" else _spec_path(file.final), spec))

    def _recording(self, tables: list[Table]) -> RecordingSpec:
        codes = self._codes() if any(s.status for s in self._tables.values()) else self.status_codes
        return RecordingSpec(self.id, tables=tables, title=self.title, provenance=self.provenance, status_codes=codes, images=list(self._images.values()))

    def _signed(self, spec: RecordingSpec) -> RecordingSpec:
        if not self.signers:
            return spec
        digest = spec.signing_digest()
        return replace(spec, signatures=[dict(signer(digest)) for signer in self.signers])

    # -- finishing

    def close(self) -> None:
        """Finishes the file (or the last rolled file) and makes `out.spec`."""
        if self._closed:
            return
        if not self._tables and not self._images:
            self._abandon()
            raise SpecError("a recording has at least one table or image: out.table(...) or out.image(...) before "
                            "closing")
        try:
            if self.rollover is None and self._file is None:
                state = next(iter(self._tables.values()))
                self._open(state, {}, 0)
            if self._file is not None:
                self._finish_file()
        except BaseException:
            self._abandon()
            raise
        self._closed = True
        if self.rollover is None:
            self._spec = self._file_specs[0][1]
        else:
            self._spec = self._signed(self.template._assemble(self._file_specs))

    def _abandon(self) -> None:
        """Leaves no file: the one being written is removed (rolled files
        already finished stay, each whole)."""
        self._closed = True
        if self._file is not None:
            file, self._file = self._file, None
            file.discard()

    def _refuse_existing(self) -> None:
        """A FileExistsError for a file already where this writer writes,
        unless overwrite=True."""
        refuse_existing(self.final, self.overwrite)
        if self.format == "csv":
            refuse_existing(_spec_path(self.final), self.overwrite)

    def _check_open(self) -> None:
        if self._closed:
            raise ValueError("this writer is closed")

    def __enter__(self) -> "RecordingWriter":
        return self

    def __exit__(self, kind: Any, error: Any, trace: Any) -> None:
        if kind is None:
            self.close()
        else:
            self._abandon()

    @property
    def spec(self) -> RecordingSpec:
        """The checked `RecordingSpec` of everything written: ready when the
        writer is closed."""
        if self._spec is None:
            if self._closed:
                raise ValueError("this writer failed, so it has no spec: the file it was writing was removed")
            raise ValueError("out.spec is ready once the writer is closed (at the end of its with block)")
        return self._spec

    @property
    def template(self) -> Any:
        """The `RecordingSpecTemplate` that reads every file of a writer with
        rollover: a glob of their names, `parts_from_files`, `updates:
        "append"`."""
        from .templates import Glob, RecordingSpecTemplate, TableTemplate

        if self.rollover is None:
            raise ValueError("out.template reads the files of a writer with rollover=; this one wrote one file: use "
                             "out.spec")
        if not self._tables:
            raise ValueError("out.template needs the table: out.table(...) first")
        codes = self._codes() if any(s.status for s in self._tables.values()) else self.status_codes
        return RecordingSpecTemplate(
            files=Glob(os.path.join(self.folder, self._glob)), parts_from_files=True, updates="append", id=self.id,
            title=self.title, provenance=self.provenance, status_codes=codes,
            tables=[TableTemplate(s.name, columns=s.columns, x=s.table.x, gap_over=s.table.gap_over)
                    for s in self._tables.values()])


_AXIS_KEYS = {"row_axis": "rowAxis", "column_axis": "columnAxis"}


def _probe_axis(axis: ImageAxis | None, dataset: str) -> ImageAxis | None:
    """`axis` with numpy coordinates stood in for by a spec of their
    length, to check the image before it is written."""
    if axis is None or not isinstance(axis.coordinates, np.ndarray):
        return axis
    return replace(axis, **{axis.stored_as: Hdf5("probe.h5", dataset, rows=(0, len(axis.coordinates)))})


__all__ = ["CsvOptions", "Every", "EveryRows", "Hdf5Options", "RecordingWriter"]
