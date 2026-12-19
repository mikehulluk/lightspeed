"""Reading a `RecordingSpec` (doc/seriessource.md, section 7.4).

Opening opens no file. A part's arrays open when first used, each as its
column's type, checked to have the part's row count. Values are checked as
they are read: category codes listed, status codes declared, stored x never
decreasing.

A recording keeps at most `MAX_OPEN_READERS` readers open, closing the least
recently used; one closed so is opened again when next read, and must find
its file with the identity it first had, or `SourceChangedError` (section
13.2): so a folder of a few hundred files stays within the operating
system's limit on open files, and values never change silently.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Mapping

import numpy as np

from .arrays import _plain_int
from .canonical import digest
from .csvarrays import Csv, CsvShare, _type_of
from .errors import Error, SourceChangedError, SpecError
from .hashing import BLOCK_ROWS
from .images import ImageReaders
from .ranges import Range, exact_key, key_gap, parse_period, period_kind
from .recordings import RecordingSpec, Table, _group_key, _open_type

_SourceCheck = Callable[[np.ndarray, int], None]

# Readers a recording keeps open at once (section 13.2).
MAX_OPEN_READERS = 64


@contextmanager
def _marked(array: Any) -> Iterator[None]:
    """Every `ss.Error` raised inside is marked with the level-1 spec it
    came from (`error.array`), unless an inner one already marked it."""
    try:
        yield
    except Error as error:
        if error.array is None:
            error.array = array
        raise


class ColumnSource:
    """An `ArraySource` of a column of one part: values
    of the column's type, checked as they are read. Its reader may be closed
    while it is not in use (`MAX_OPEN_READERS`) and is opened again when it
    is next read. `array` is its level-1 spec: every `ss.Error` raised
    opening or reading it carries it as `error.array`."""

    def __init__(self, recording: "Recording", opener: Callable[[], Any], inner: Any, where: str,
                 checks: list[_SourceCheck], array: Any = None) -> None:
        self.array = array
        self._recording = recording
        self._opener = opener
        self._inner: Any = inner
        self._where = where
        self._checks = checks
        self._length = inner.length
        self._dtype = inner.dtype
        self._identity = inner.identity()  # what it must still be when opened again
        self._closed = False

    @property
    def length(self) -> int:
        return self._length

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    def _raw(self, start: int, end: int) -> np.ndarray:
        with self._recording._lock, _marked(self.array):
            inner = self._recording._use(self)
            return inner.read(start, end)

    def read(self, start: int, stop: int) -> np.ndarray:
        values = self._raw(start, stop)
        with _marked(self.array):
            for check in self._checks:
                check(values, start)
        return values

    def iter_blocks(self, block_size: int) -> Iterator[np.ndarray]:
        for start in range(0, self.length, block_size):
            yield self.read(start, min(start + block_size, self.length))

    def identity(self) -> str:
        with self._recording._lock, _marked(self.array):
            return self._recording._use(self).identity()

    def _reopen(self) -> None:
        """Opens the reader again, which must find what was first opened."""
        inner = self._opener()
        try:
            if inner.identity() != self._identity:
                raise SourceChangedError(f"{self._where} has changed since it was first opened (its reader was "
                                         "closed to keep few files open, and opened again)")
        except BaseException:
            inner.close()
            raise
        self._inner = inner

    def _shut(self) -> None:
        inner, self._inner = self._inner, None
        if inner is not None:
            inner.close()

    def close(self) -> None:
        with self._recording._lock:
            self._closed = True
            self._recording._lru.pop(self, None)
            self._shut()

    def __repr__(self) -> str:
        return f"<ColumnSource {self._where}: {self.length} rows of {self.dtype}>"


class _Lazy(Mapping[str, ColumnSource]):
    def __init__(self, names: list[str], opener: Callable[[str], ColumnSource]) -> None:
        self._names = names
        self._opener = opener

    def __getitem__(self, name: str) -> ColumnSource:
        if name not in self._names:
            raise KeyError(name)
        return self._opener(name)

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)


class RangeSource:
    """An x column's range, read (section 7.4): its values worked out
    exactly, as its column's type gives them. `start` is the exact place of
    the part's row 0 and `step` the step: `Fraction`s of a second (a
    `datetime`, its start since 1970-01-01T00:00:00Z), `Fraction`s in the
    column's unit (a number), or for a calendar the first period's text and
    a whole number of periods. `array` is the `ss.Range`."""

    def __init__(self, table: "TableReader", number: int, name: str, count: int) -> None:
        resolved = table.table.range_x(number)
        self.array = table.table.parts[number].arrays[name]
        self._table, self._number, self._resolved = table, number, resolved
        self._where = f"table {table.name!r}, part {number}, arrays[{name!r}]"
        self.start = str(resolved.first) if resolved.kind == "period" else resolved.first
        self.step = resolved.step
        self.length = count
        self.dtype = np.dtype(object) if resolved.dtype == "calendarPeriod" else resolved.values(0, 0).dtype
        self._ordered = False  # whether row 0 was checked against the part before

    def read(self, start: int, stop: int) -> np.ndarray:
        if not (_plain_int(start) and _plain_int(stop) and 0 <= start <= stop <= self.length):
            raise IndexError(f"rows {start} to {stop} are not within the array's {self.length}")
        if start == 0 and stop > 0 and not self._ordered:
            with self._table._lock:
                self._table._range_after_stored(self._number, self._where)
            self._ordered = True
        return self._resolved.values(int(start), int(stop))

    def iter_blocks(self, block_size: int) -> Iterator[np.ndarray]:
        for start in range(0, self.length, block_size):
            yield self.read(start, min(start + block_size, self.length))

    def identity(self) -> str:
        return digest(self._resolved.identity_json(self.length))

    def close(self) -> None:
        pass

    def __repr__(self) -> str:
        return f"<RangeSource {self._where}: {self.length} rows from {self.start} by {self.step}>"


class PartReader:
    """A part opened for reading (section 7.4): its rows' `positions`,
    readers of its `arrays` and `status`, each opened when first used, and
    `x`, the reader of its x column (a `RangeSource` for a range), or None
    for a table without x. The recording that gave it closes them."""

    def __init__(self, table: "TableReader", number: int, positions: tuple[int, int],
                 joins: Callable[[], bool]) -> None:
        part = table.table.parts[number]
        self._table = table
        self.number = number
        self.positions = positions
        self._joins = joins
        self._joined: bool | None = None
        self.arrays: Mapping[str, Any] = _Lazy(
            list(part.arrays), lambda name: table._source(number, "arrays", name))
        self.status: Mapping[str, ColumnSource] = _Lazy(
            list(part.status or {}), lambda name: table._source(number, "status", name))

    @property
    def table(self) -> Table:
        """The table spec it is a part of."""
        return self._table.table

    @property
    def x(self) -> Any:
        """The reader of its x column, or None for a table without x."""
        name = self._table.table.x
        return None if name is None else self.arrays[name]

    @property
    def joins_previous(self) -> bool:
        """Whether its rows run straight on from the part before with rows,
        so a plot draws no break between them (section 7.3): never for a
        table's first part; for a table without x, always; with gapOver,
        when its first x is within gapOver of the last x before it (reading
        those two rows of stored x); without, for a range part when it
        continues the range before it exactly, and always for stored x."""
        if self._joined is None:
            self._joined = self._joins()
        return self._joined

    @property
    def row_count(self) -> int:
        return self.positions[1] - self.positions[0]

    def __repr__(self) -> str:
        return f"<PartReader {self.number}: positions {self.positions}>"


class ColumnReader:
    """One column of an open recording, read through every part of its
    table (section 7.4). Rows are addressed by table position: `positions`
    is the first and the one after the last, from the table's
    `firstPosition`. `read()` gives every row; `read(start, stop)` the rows
    at those positions, across parts. `status` reads the column's status
    codes the same way, or is None when no part gives them."""

    def __init__(self, table: "TableReader", name: str, kind: str = "arrays") -> None:
        self.table = table
        self.name = name
        self._kind = kind
        self._parts: list[PartReader] | None = None

    def _all(self) -> list[PartReader]:
        if self._parts is None:
            self._parts = list(self.table.parts())
        return self._parts

    @property
    def positions(self) -> tuple[int, int]:
        parts = self._all()
        first = self.table.table.first_position or 0
        return (first, parts[-1].positions[1]) if parts else (first, first)

    @property
    def length(self) -> int:
        low, high = self.positions
        return high - low

    @property
    def dtype(self) -> np.dtype:
        dtype, nullable = _open_type(self.table.table, self.name, self._kind)
        if self.name == self.table.table.x and self._kind == "arrays":
            for part in self._all():
                return part.arrays[self.name].dtype  # a range's type is the one it gives
        return _type_of(dtype, nullable)

    @property
    def status(self) -> "ColumnReader | None":
        if self._kind == "status":
            return None
        if not any(self.name in (part.status or {}) for part in self.table.table.parts):
            return None
        return ColumnReader(self.table, self.name, "status")

    def read(self, start: int | None = None, stop: int | None = None) -> np.ndarray:
        low, high = self.positions
        start = low if start is None else start
        stop = high if stop is None else stop
        if not (_plain_int(start) and _plain_int(stop) and low <= start <= stop <= high):
            raise IndexError(f"positions {start} to {stop} are not within column {self.name!r}'s {low} to {high}")
        pieces = []
        for part in self._all():
            a, b = part.positions
            if b <= start or a >= stop:
                continue
            readers = part.arrays if self._kind == "arrays" else part.status
            if self.name not in readers:
                raise SpecError(f"table {self.table.name!r}, part {part.number} gives no status for column "
                                f"{self.name!r}, though other parts do")
            pieces.append(readers[self.name].read(max(start, a) - a, min(stop, b) - a))
        if not pieces:
            return np.empty(0, dtype=self.dtype)
        return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)

    def __repr__(self) -> str:
        what = "status of " if self._kind == "status" else ""
        return f"<ColumnReader {what}{self.name!r} of table {self.table.name!r}>"


class TableReader:
    """A table of an open recording."""

    def __init__(self, recording: "Recording", table: Table) -> None:
        self.recording = recording
        self.table = table
        self._counts: list[int | None] = [part.known_count() for part in table.parts]
        self._sources: dict[tuple[int, str, str], Any] = {}
        self._shares: dict[Any, CsvShare] = {}  # one per CSV file, format, range and check of a part
        self._lock = recording._lock

    @property
    def name(self) -> str:
        return self.table.name

    @property
    def columns(self) -> Any:
        return self.table.columns

    def count(self, number: int) -> int:
        """Part `number`'s row count: its `rowCount`, a binary extent, or the
        length of its first file array, opened for it."""
        with self._lock:
            if self._counts[number] is None:
                kind, name, _ = next(self.table.parts[number].all_arrays())
                self._source(number, kind, name)
            return self._counts[number]

    def parts(self) -> Iterator[PartReader]:
        """A `PartReader` for each part with rows, in order. Range parts
        follow the range part before them strictly (SourceChangedError
        once counts read from files show they do not)."""
        table = self.table
        position = table.first_position or 0
        previous = None  # the part before with rows
        for number, part in enumerate(table.parts):
            count = self.count(number)
            if count == 0:
                continue
            resolved, before = table.range_x(number), None if previous is None else table.range_x(previous)
            if resolved is not None and before is not None and \
                    not resolved.key(0) > before.key(self.count(previous) - 1):
                raise SourceChangedError(f"table {table.name!r}: part {number} begins before part {previous} ends "
                                         f"(it has {count} rows); parts may not overlap")
            yield PartReader(self, number, (position, position + count),
                             lambda number=number, previous=previous: self._joins(number, previous))
            previous = number
            position += count

    def _joins(self, number: int, previous: int | None) -> bool:
        if previous is None:
            return False
        table = self.table
        if table.x is None:
            return True
        gap = table.gap()
        with self._lock:
            if gap is not None:
                return key_gap(self._last_key(previous), self._first_key(number)) <= gap
        resolved, before = table.range_x(number), table.range_x(previous)
        if resolved is None:
            return True
        return before is not None and before.step == resolved.step and \
            before.at(self.count(previous)) == resolved.at(0)

    # -- opening arrays

    def _source(self, number: int, kind: str, name: str) -> Any:
        with self._lock:
            key = (number, kind, name)
            if key in self._sources:
                return self._sources[key]
            self.recording._check_open()
            table = self.table
            part = table.parts[number]
            spec = getattr(part, kind)[name]
            if isinstance(spec, Range):
                source = RangeSource(self, number, name, self.count(number))
                self._sources[key] = source
                return source
            where = f"table {table.name!r}, part {number}, {kind}[{name!r}]"
            dtype, nullable = _open_type(table, name, kind)

            def opener() -> Any:
                if isinstance(spec, Csv):
                    share = self._shares.setdefault((number, _group_key(spec), spec.check), CsvShare())
                    return spec.open(dtype, nullable=nullable, share=share)
                return spec.open(dtype, nullable=nullable)

            with _marked(spec):
                inner = opener()
                try:
                    if self._counts[number] is None:
                        self._counts[number] = inner.length
                    elif inner.length != self._counts[number]:
                        raise SourceChangedError(f"{where} has {inner.length} rows, but its part has "
                                                 f"{self._counts[number]}")
                    source = ColumnSource(self.recording, opener, inner, where,
                                          self._checks(number, kind, name, where), spec)
                except BaseException:
                    inner.close()
                    raise
            self._sources[key] = source
            self.recording._opened.append(source)
            self.recording._use(source)
            return source

    def _checks(self, number: int, kind: str, name: str, where: str) -> list[_SourceCheck]:
        checks: list[_SourceCheck] = []
        if kind == "status":
            codes = self.recording.spec.status_codes or ()
            checks.append(_listed({c.code for c in codes}, where, "status code", "is not declared in statusCodes"))
            return checks
        column = self.table.columns[name]
        if column.categories is not None:
            checks.append(_listed(set(column.categories), where, "category code", "is not one of its categories"))
        if name == self.table.x:
            checks.append(self._order_check(number, where))
        return checks

    # -- the order of x (section 7.2)

    def _first_key(self, number: int) -> Any:
        """The exact place of part `number`'s first row (reading it if stored)."""
        resolved = self.table.range_x(number)
        if resolved is not None:
            return resolved.key(0)
        return self._stored_key(number, 0)

    def _last_key(self, number: int) -> Any:
        """The exact place of part `number`'s last row (reading it if stored)."""
        count = self.count(number)
        resolved = self.table.range_x(number)
        if resolved is not None:
            return resolved.key(count - 1)
        return self._stored_key(number, count - 1)

    def _stored_key(self, number: int, row: int) -> Any:
        where = f"table {self.name!r}, part {number}, arrays[{self.table.x!r}]"
        values = self._source(number, "arrays", self.table.x)._raw(row, row + 1)
        self._keys(values, where, row)  # a value that is no place raises
        return exact_key(values[0], self.table.x_column)

    def _previous(self, number: int) -> int | None:
        """The part before part `number` with rows, if any."""
        for previous in range(number - 1, -1, -1):
            if self.count(previous):
                return previous
        return None

    def _range_after_stored(self, number: int, where: str) -> None:
        """A range part's first row is not before the last row of a stored
        part before it (range parts are checked against each other in
        parts())."""
        previous = self._previous(number)
        if previous is None or self.table.range_x(previous) is not None:
            return
        _not_before(self._last_key(previous), self._first_key(number), where, "its first row")

    def _keys(self, values: np.ndarray, where: str, row: int) -> Any:
        """Stored x values as something ordered exactly (int64 or Periods),
        or raises for a value that is no place."""
        column = self.table.x_column
        dtype = column.dtype
        if dtype in ("datetime", "date"):
            if np.isnat(values).any():
                at = int(np.argmax(np.isnat(values)))
                raise SourceChangedError(f"{where}, row {row + at} has no time")
            if dtype == "date":
                first = _period_starts(values, period_kind(column))
                if not first.all():
                    at = int(np.argmax(~first))
                    raise SourceChangedError(f"{where}, row {row + at}: {values[at]} is not the first day of a "
                                             f"{period_kind(column)}")
            return values.view(np.int64)
        if dtype != "calendarPeriod":
            if values.dtype.kind == "f" and not np.isfinite(values).all():
                at = int(np.argmax(~np.isfinite(values)))
                raise SourceChangedError(f"{where}, row {row + at}: {values[at]} is not a place on x")
            return values
        keys = []
        kind = None
        for at, text in enumerate(values.tolist()):
            try:
                period = parse_period(text, "a period")
            except Exception:
                raise SourceChangedError(f"{where}, row {row + at}: {text!r} is not a calendar period") from None
            if kind is not None and period.kind != kind:
                raise SourceChangedError(f"{where}, row {row + at}: {text!r} is a {period.kind}, but the column "
                                         f"holds {kind}s")
            kind = period.kind
            keys.append(period)
        return keys

    def _order_check(self, number: int, where: str) -> _SourceCheck:
        """Checks every block a read touches, whole, the first time it is
        touched, and each block's first row against the row before it: so a
        decrease is found whichever rows are read (section 7.2)."""
        checked: set[int] = set()
        name = self.table.x

        def check(values: np.ndarray, start: int) -> None:
            if len(values) == 0:
                return
            end = start + len(values)
            for block in range(start // BLOCK_ROWS, (end - 1) // BLOCK_ROWS + 1):
                if block in checked:
                    continue
                low = block * BLOCK_ROWS
                high = min(low + BLOCK_ROWS, self.count(number))
                if low >= start and high <= end:
                    rows = values[low - start:high - start]
                else:
                    rows = self._source(number, "arrays", name)._raw(low, high)
                self._ordered(number, rows, low, where)
                checked.add(block)
        return check

    def _ordered(self, number: int, values: np.ndarray, start: int, where: str) -> None:
        """Rows from `start` do not decrease, nor from the row before them."""
        keys = self._keys(values, where, start)
        if isinstance(keys, np.ndarray):
            falls = np.flatnonzero(np.diff(keys) < 0)
            if falls.size:
                raise SourceChangedError(f"{where}: the x at row {start + int(falls[0]) + 1} is before the "
                                         "row before it; x may not decrease")
        else:
            for at in range(1, len(keys)):
                if keys[at] < keys[at - 1]:
                    raise SourceChangedError(f"{where}: the period at row {start + at} is before the row before "
                                             "it; x may not decrease")
        if start > 0:
            before = self._stored_key(number, start - 1)
        else:
            previous = self._previous(number)
            before = None if previous is None else self._last_key(previous)
        if before is not None:
            place = f"row {start}" if start else "its first row"
            _not_before(before, exact_key(values[0], self.table.x_column), where, place)


def _not_before(before: Any, first: Any, where: str, place: str) -> None:
    """`first` (an exact key) is not before `before`, or SourceChangedError."""
    if isinstance(before, tuple) and before[0] != first[0]:
        raise SourceChangedError(f"{where}: {place} is a {first[0]}, but the row before it is a {before[0]}; a "
                                 "column holds one kind of period")
    if first < before:
        raise SourceChangedError(f"{where}: the x at {place} is before the row before it (in this part or the part "
                                 "before); x may not decrease")


def _period_starts(days: np.ndarray, unit: str) -> np.ndarray:
    """Whether each date is the first day of a period of `unit`."""
    if unit == "day":
        return np.ones(len(days), dtype=bool)
    if unit == "week":
        return days.view(np.int64) % 7 == 4  # 1970-01-01 was a Thursday; Mondays are 4 days on
    month = days.astype("datetime64[M]")
    starts = month.astype("datetime64[D]") == days
    if unit == "month":
        return starts
    if unit == "quarter":
        return starts & (month.view(np.int64) % 3 == 0)
    return days.astype("datetime64[Y]").astype("datetime64[D]") == days


def _listed(allowed: set[int], where: str, what: str, problem: str) -> _SourceCheck:
    allowed_array = np.array(sorted(allowed), dtype=np.int64)

    def check(values: np.ndarray, start: int) -> None:
        if values.dtype.kind == "f":
            present = ~np.isnan(values)
            bad = present & ~np.isin(values, allowed_array)
        else:
            bad = ~np.isin(values, allowed_array)
        if bad.any():
            at = int(np.argmax(bad))
            value = values[at]
            raise SourceChangedError(f"{where}, row {start + at}: {what} {int(value)} {problem}")
    return check


class Recording:
    """An open `RecordingSpec`. Opening opens no file; closing closes every
    reader it opened. `images` maps each image's name to its `ImageReader`
    (section 18.2)."""

    def __init__(self, spec: RecordingSpec) -> None:
        self.spec = spec
        # One lock for the recording: its readers are opened, read, and
        # closed to keep few open, by one thread at a time.
        self._lock = threading.RLock()
        self._opened: list[ColumnSource] = []
        self._lru: OrderedDict[ColumnSource, None] = OrderedDict()  # those open now, least recently used first
        self._closed = False
        self._tables = {table.name: TableReader(self, table) for table in spec.tables}
        self.images = ImageReaders(self, spec.images)

    def table(self, name: str) -> TableReader:
        return self._tables[name]

    def table_of(self, column: str) -> TableReader:
        """The table holding `column`."""
        return self._tables[self.spec.table_of(column).name]

    def column(self, name: str) -> ColumnReader:
        """Column `name`, read through every part of its table."""
        return ColumnReader(self.table_of(name), name)

    @property
    def tables(self) -> list[TableReader]:
        return list(self._tables.values())

    def _check_open(self) -> None:
        if self._closed:
            raise Error("this recording is closed")

    def _use(self, source: ColumnSource) -> Any:
        """`source`'s reader, opened again if it was closed, as the most
        recently used; the least recently used beyond `MAX_OPEN_READERS`
        are closed."""
        with self._lock:
            self._check_open()
            if source._closed:
                raise Error(f"the reader of {source._where} is closed")
            if source._inner is None:
                source._reopen()
            self._lru[source] = None
            self._lru.move_to_end(source)
            while len(self._lru) > MAX_OPEN_READERS:
                oldest, _ = self._lru.popitem(last=False)
                oldest._shut()
            return source._inner

    @property
    def open_readers(self) -> int:
        """How many readers are open now (at most `MAX_OPEN_READERS`)."""
        return len(self._lru)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            opened, self._opened = self._opened, []
            for source in opened:
                source.close()
            self.images.close()

    def __enter__(self) -> "Recording":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


__all__ = ["MAX_OPEN_READERS", "ColumnReader", "ColumnSource", "PartReader", "RangeSource", "Recording", "TableReader"]
