"""Reading a `RecordingSpec` (doc/seriessource.md, section 7.4).

Opening opens no file. A part's arrays open when first used, each as its
column's type, checked to have the part's row count. Values are checked as
they are read: category codes listed, status codes declared, the times of an
irregular index never decreasing.

A recording keeps at most `MAX_OPEN_READERS` readers open, closing the least
recently used; one closed so is opened again when next read, and must find
its file with the identity it first had, or `SourceChangedError` (section
13.2): so a folder of a few hundred files stays within the operating
system's limit on open files, and values never change silently.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from contextlib import contextmanager
from fractions import Fraction
from typing import Any, Callable, Iterator, Mapping

import numpy as np

from .arrays import _plain_int
from .csvarrays import CsvColumn, CsvShare
from .errors import Error, SourceChangedError
from .hashing import BLOCK_ROWS
from .recordings import RecordingSpec, Table, _after, _group_key, _open_type
from .timeindex import SECONDS, IrregularCalendar, IrregularTime, PartIndex, parse_period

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
    """An `ArraySource` (or `StringSource`) of a column of one part: values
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
        self.strings = not hasattr(inner, "read_range")
        self._length = inner.length
        self._dtype = np.dtype(object) if self.strings else inner.dtype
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
            return inner.read_strings(start, end) if self.strings else inner.read_range(start, end)

    def read_range(self, start: int, end: int) -> np.ndarray:
        values = self._raw(start, end)
        with _marked(self.array):
            for check in self._checks:
                check(values, start)
        return values

    read_strings = read_range

    def iter_blocks(self, block_size: int) -> Iterator[np.ndarray]:
        for start in range(0, self.length, block_size):
            yield self.read_range(start, min(start + block_size, self.length))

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


class PartReader:
    """A part opened for reading (section 7.4): its rows' `positions`, its
    exact `index`, and readers of its `arrays` and `status`, each opened when
    first used. The recording that gave it closes them."""

    def __init__(self, table: "TableReader", number: int, positions: tuple[int, int], index: PartIndex,
                 joins_previous: bool) -> None:
        part = table.table.parts[number]
        self._table = table
        self.number = number
        self.positions = positions
        self.index = index
        # Whether its rows run straight on from the part before with rows,
        # so a plot draws no break between them: for a regular index, its
        # first time is the last time before it plus a step; for
        # irregularTime over numbers, it counts from the same start; for
        # other irregular indexes and none, always; never for a table's
        # first part.
        self.joins_previous = joins_previous
        self.arrays: Mapping[str, ColumnSource] = _Lazy(
            list(part.arrays), lambda name: table._source(number, "arrays", name))
        self.status: Mapping[str, ColumnSource] = _Lazy(
            list(part.status or {}), lambda name: table._source(number, "status", name))

    @property
    def row_count(self) -> int:
        return self.positions[1] - self.positions[0]

    def index_values(self, start: int = 0, stop: int | None = None) -> np.ndarray:
        """The index of the part's rows `start` to `stop` (default: to its
        end), counted from its first row, one value a row:

        - `none`: positions, int64 (the table's, so `positions[0]` first);
        - `regularInt`: int64, exactly;
        - `regularFloat`: float64, each the float nearest the exact
          start + row × step;
        - `regularTime`: datetime64[ns] for moments (UTC), timedelta64[ns]
          for elapsed times: exact when the time is a whole number of
          nanoseconds, else the nearest (a "1/3 s" step), half up; a moment
          outside the years 1678 to 2262 raises;
        - `regularCalendar`: the periods as text, an object array, as a
          `calendarPeriod` column holds them ("2024-01", "2024-W03");
        - an irregular index (`irregularTime`, `irregularCalendar`,
          `irregularArray`): its column's values as the column gives them,
          read and checked (`arrays[index.column]`). Over numbers (an
          `irregularTime` with a unit), a row's time is `index.start` +
          value × unit.
        """
        count = self.row_count
        stop = count if stop is None else stop
        if not (_plain_int(start) and _plain_int(stop) and 0 <= start <= stop <= count):
            raise IndexError(f"rows {start} to {stop} are not within the part's {count}")
        start, stop = int(start), int(stop)
        at = self.index
        if at.column is not None:
            return self.arrays[at.column].read_range(start, stop)
        rows = np.arange(start, stop, dtype=np.int64)
        if at.kind == "none":
            return at.first + rows
        if at.kind == "regularCalendar":
            return _periods(parse_period(at.first, "a period"), at.step, rows)
        if at.kind == "regularInt":
            numbers, _ = _numerators(at.first, at.step, start, stop)
            if numbers.dtype != np.int64:
                raise Error(f"table {self._table.name!r}, part {self.number}: its index passes ±2^62, beyond what "
                            "int64 holds here")
            return numbers
        if at.kind == "regularFloat":
            numbers, denominator = _numerators(at.first, at.step, start, stop)
            if numbers.dtype == np.int64 and np.abs(numbers).max(initial=0) <= 2**53 and denominator <= 2**53:
                return numbers.astype(np.float64) / np.float64(denominator)  # one rounding: exact
            return np.array([n / denominator for n in numbers.tolist()], dtype=np.float64)
        # regularTime
        numbers, denominator = _numerators(at.first * 10**9, at.step * 10**9, start, stop)
        nanoseconds = _round_div(numbers, denominator)
        if nanoseconds.dtype != np.int64:
            raise Error(f"table {self._table.name!r}, part {self.number}: its times pass what datetime64[ns] holds "
                        "(the years 1678 to 2262)")
        return nanoseconds.view("datetime64[ns]" if at.clock else "timedelta64[ns]")

    def __repr__(self) -> str:
        return f"<PartReader {self.number}: positions {self.positions}, {self.index.kind}>"


class TableReader:
    """A table of an open recording."""

    def __init__(self, recording: "Recording", table: Table) -> None:
        self.recording = recording
        self.table = table
        self._counts: list[int | None] = [part.known_count() for part in table.parts]
        self._sources: dict[tuple[int, str, str], ColumnSource] = {}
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
        length of its first column, opened for it."""
        with self._lock:
            if self._counts[number] is None:
                self._source(number, "arrays", self.table.columns[0].name)
            return self._counts[number]

    def parts(self) -> Iterator[PartReader]:
        """A `PartReader` for each part with rows, in order."""
        table = self.table
        index = table.index
        position = table.first_position or 0
        last = None  # the last time of the part before, for a regular index
        start = None  # the start of the part before, for irregularTime over numbers
        first_part = True
        for number, part in enumerate(table.parts):
            count = self.count(number)
            if count == 0:
                continue
            if index.regular:
                first = index.place(part.start, part.start_row)
                if last is not None and not _after(first, last):
                    raise SourceChangedError(f"table {table.name!r}: part {number} begins before the part before it "
                                             f"ends (it has {count} rows); parts may not overlap")
                joins = last is not None and first == index.next(last)
                last = index.last(first, count)
            elif isinstance(index, IrregularTime) and index.unit is not None:
                place = index.place(part.start, None)
                joins = start is not None and place == start
                start = place
            else:
                joins = not first_part
            yield PartReader(self, number, (position, position + count),
                             index.part_index(part.start, part.start_row, position), joins)
            first_part = False
            position += count

    # -- opening arrays

    def _source(self, number: int, kind: str, name: str) -> ColumnSource:
        with self._lock:
            key = (number, kind, name)
            if key in self._sources:
                return self._sources[key]
            self.recording._check_open()
            table = self.table
            part = table.parts[number]
            spec = getattr(part, kind)[name]
            where = f"table {table.name!r}, part {number}, {kind}[{name!r}]"
            dtype, nullable = _open_type(table, name, kind)

            def opener() -> Any:
                if isinstance(spec, CsvColumn):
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
        index = self.table.index
        if name == index.column and isinstance(index, (IrregularTime, IrregularCalendar)):
            checks.append(self._order_check(number, where))
        elif name == index.column and index.column is not None:
            checks.append(_finite(where))
        return checks

    # -- the order of times (section 7.2)

    def _keys(self, number: int, values: np.ndarray, where: str, row: int) -> list[Any]:
        """Each value's time as something ordered exactly, or raises for a
        value that is not a time."""
        index = self.table.index
        if isinstance(index, IrregularTime):
            if index.unit is None:  # datetime64[ns]
                if np.isnat(values).any():
                    at = int(np.argmax(np.isnat(values)))
                    raise SourceChangedError(f"{where}, row {row + at} has no time")
                return values.view(np.int64)
            if values.dtype.kind == "f" and not np.isfinite(values).all():
                at = int(np.argmax(~np.isfinite(values)))
                raise SourceChangedError(f"{where}, row {row + at}: {values[at]} is not a time")
            return values
        if index.unit is not None:  # dates, each the first day of a period
            if np.isnat(values).any():
                at = int(np.argmax(np.isnat(values)))
                raise SourceChangedError(f"{where}, row {row + at} has no date")
            first = _period_starts(values, index.unit)
            if not first.all():
                at = int(np.argmax(~first))
                raise SourceChangedError(f"{where}, row {row + at}: {values[at]} is not the first day of a "
                                         f"{index.unit}")
            return values.view(np.int64)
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

    def _exact(self, number: int, key: Any) -> Any:
        """A key comparable across parts: over a number column, the part's
        start + value × unit, exactly."""
        index = self.table.index
        if isinstance(index, IrregularTime) and index.unit is not None:
            start = index.place(self.table.parts[number].start, None)
            return start.seconds + Fraction(key.item() if hasattr(key, "item") else key) * SECONDS[index.unit]
        return key.item() if hasattr(key, "item") else key

    def _order_check(self, number: int, where: str) -> _SourceCheck:
        """Checks every block a read touches, whole, the first time it is
        touched, and each block's first row against the row before it: so a
        decrease is found whichever rows are read (section 7.2)."""
        checked: set[int] = set()
        name = self.table.index.column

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
        keys = self._keys(number, values, where, start)
        if isinstance(keys, np.ndarray):
            falls = np.flatnonzero(np.diff(keys) < 0)
            if falls.size:
                raise SourceChangedError(f"{where}: the time at row {start + int(falls[0]) + 1} is before the "
                                         "row before it; times may not decrease")
        else:
            for at in range(1, len(keys)):
                if keys[at] < keys[at - 1]:
                    raise SourceChangedError(f"{where}: the period at row {start + at} is before the row before "
                                             "it; times may not decrease")
        before = self._before(number, start, where)
        if before is not None:
            first = self._exact(number, keys[0])
            if _kind_differs(before, first) or first < before:
                place = f"row {start}" if start else "its first row"
                raise SourceChangedError(f"{where}: the time at {place} is before the row before it (in this "
                                         "part or the part before); times may not decrease")

    def _before(self, number: int, start: int, where: str) -> Any:
        """The exact time of the row before row `start` of part `number`:
        in this part, or the last of the part before with rows."""
        name = self.table.index.column
        if start > 0:
            source = self._source(number, "arrays", name)
            return self._exact(number, self._keys(number, source._raw(start - 1, start), where, start - 1)[0])
        for previous in range(number - 1, -1, -1):
            count = self.count(previous)
            if count:
                source = self._source(previous, "arrays", name)
                return self._exact(previous, self._keys(previous, source._raw(count - 1, count), where, count - 1)[0])
        return None


# --- index values (PartReader.index_values) ----------------------------------

_INT64_SAFE = 2**62


def _numerators(first: Fraction, step: Fraction, start: int, stop: int) -> tuple[np.ndarray, int]:
    """(first + row × step for rows `start` to `stop`, as numerators over
    one denominator; that denominator). int64 while every value and
    product stays within ±2^62, else an object array of Python ints."""
    first, step = Fraction(first), Fraction(step)
    denominator = math.lcm(first.denominator, step.denominator)
    a, b = int(first * denominator), int(step * denominator)
    ends = (a, b, a + start * b, a + max(stop - 1, start) * b)
    if all(abs(value) < _INT64_SAFE for value in ends):
        return a + np.arange(start, stop, dtype=np.int64) * b, denominator
    return a + np.arange(start, stop, dtype=np.int64).astype(object) * b, denominator


def _round_div(numbers: np.ndarray, denominator: int) -> np.ndarray:
    """numbers / denominator, rounded half up to whole numbers: int64, or
    an object array if one does not fit."""
    if denominator == 1:
        result = numbers
    elif numbers.dtype == np.int64 and denominator < _INT64_SAFE:
        whole, rest = np.divmod(numbers, denominator)
        return whole + (rest >= denominator - rest)
    else:
        result = np.array([(2 * n + denominator) // (2 * denominator) for n in numbers.tolist()], dtype=object)
    if result.dtype == object:
        if all(-2**63 < n < 2**63 for n in result.tolist()):
            return result.astype(np.int64)
    return result


def _periods(first: Any, step: int, rows: np.ndarray) -> np.ndarray:
    """The text of the periods `first` + row × `step`, as Period gives it."""
    ordinals = first.ordinal + rows * step
    kind = first.kind
    if kind == "day":
        text = np.datetime_as_string((ordinals - _EPOCH_ORDINAL).astype("datetime64[D]"), unit="D")
    elif kind == "month":
        text = np.datetime_as_string((ordinals - 1970 * 12).astype("datetime64[M]"), unit="M")
    elif kind == "year":
        text = np.datetime_as_string((ordinals - 1970).astype("datetime64[Y]"), unit="Y")
    elif kind == "quarter":
        years = np.datetime_as_string((ordinals // 4 - 1970).astype("datetime64[Y]"), unit="Y")
        text = np.char.add(np.char.add(years, "-Q"), (ordinals % 4 + 1).astype(str))
    else:  # week: its Monday's ordinal is ordinal × 7 + 1; its ISO year is its Thursday's
        thursdays = (ordinals * 7 + 4 - _EPOCH_ORDINAL).astype("datetime64[D]")
        years = thursdays.astype("datetime64[Y]")
        weeks = (thursdays - years.astype("datetime64[D]")).astype(np.int64) // 7 + 1
        text = np.char.add(np.char.add(np.datetime_as_string(years, unit="Y"), "-W"),
                           np.char.zfill(weeks.astype(str), 2))
    return np.asarray(text, dtype=object)


_EPOCH_ORDINAL = 719163  # date(1970, 1, 1).toordinal()


def _finite(where: str) -> _SourceCheck:
    """An irregularArray's column: any order, but every row a value."""
    def check(values: np.ndarray, start: int) -> None:
        if values.dtype.kind == "f":
            bad = ~np.isfinite(values)
        elif values.dtype.kind == "M":
            bad = np.isnat(values)
        else:
            return
        if bad.any():
            at = int(np.argmax(bad))
            raise SourceChangedError(f"{where}, row {start + at}: {values[at]} is not a place on its index")
    return check


def _kind_differs(a: Any, b: Any) -> bool:
    return hasattr(a, "kind") and hasattr(b, "kind") and a.kind != b.kind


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
    reader it opened."""

    def __init__(self, spec: RecordingSpec) -> None:
        self.spec = spec
        # One lock for the recording: its readers are opened, read, and
        # closed to keep few open, by one thread at a time.
        self._lock = threading.RLock()
        self._opened: list[ColumnSource] = []
        self._lru: OrderedDict[ColumnSource, None] = OrderedDict()  # those open now, least recently used first
        self._closed = False
        self._tables = {table.name: TableReader(self, table) for table in spec.tables}

    def table(self, name: str) -> TableReader:
        return self._tables[name]

    def table_of(self, column: str) -> TableReader:
        """The table holding `column`."""
        return self._tables[self.spec.table_of(column).name]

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

    def __enter__(self) -> "Recording":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


__all__ = ["MAX_OPEN_READERS", "ColumnSource", "PartReader", "Recording", "TableReader"]
