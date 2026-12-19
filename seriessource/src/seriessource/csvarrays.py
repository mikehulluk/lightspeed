"""CSV columns: level-1 `csv` arrays (doc/seriessource.md, sections 5.2 to
5.4, 6.1 and 6.4).

A CSV is read in place. Its records are found by their bytes: a line end
outside quotes ends a record, found for a whole chunk at once by counting
quote characters. Fixed blocks of 65,536 records are hashed over their
bytes, and a check's block ends double as the row index, so reading rows
seeks to their block and parses only it.

Opened on its own, a column gives its text (`read_strings`); given a type
(`open(dtype="double")`), it parses each cell as that type and raises on any
cell that does not parse, naming the file, line and column.
"""

from __future__ import annotations

import codecs
import dataclasses
import datetime
import hashlib
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .arrays import (
    _KINDS,
    _os_error,
    DATA_TYPES,
    ArrayReader,
    ArraySpec,
    StringReader,
    _Core,
    _plain_int,
    _pread_into,
    _KEPT_BYTES,
    _check_type,
    time_from_json,
)
from .jsontext import _all_safe, _expect_object, _optional, _required
from .errors import SourceChangedError, SpecError
from .ranges import counted_moments
from .files import File, as_file
from .hashing import BLOCK_ROWS, is_sha256


# Types given out as strings.
_STRING_TYPES = {"text", "category", "calendarPeriod"}

# Encodings that keep ASCII bytes as they are, so records are found by bytes.
_ENCODINGS = {"utf-8", "ascii", "iso8859-1", "cp1252"}

_BOM = b"\xef\xbb\xbf"

# Bytes looked at a time when finding records.
_SCAN_BYTES = 4 << 20

# The most a header (with the lines around it) may take.
_HEADER_LIMIT = 16 << 20


# --- format -----------------------------------------------------------------


@dataclass(frozen=True)
class CsvFormat:
    """How a CSV is written (section 5.4). Each field left out (None) takes
    its default; `to_json` writes only what was set."""

    delimiter: str | None = None  # ","
    quote: str | None = None  # '"'
    encoding: str | None = None  # "utf-8"
    decimal: str | None = None  # "."
    skip_lines: int | None = None  # 0: lines before the header
    header: bool | None = None  # True
    skip_after_header: int | None = None  # 0: lines after it, such as units
    missing: str | None = None  # "": the text that means no value

    _JSON = {"delimiter": "delimiter", "quote": "quote", "encoding": "encoding", "decimal": "decimal",
             "skip_lines": "skipLines", "header": "header", "skip_after_header": "skipAfterHeader", "missing": "missing"}

    def __post_init__(self) -> None:
        r = self.resolved()
        for name in ("delimiter", "quote"):
            value = r[name]
            if not isinstance(value, str) or len(value) != 1 or not value.isascii() or value in "\r\n":
                raise SpecError(f"a CSV's {name} is one ASCII character, not a line end, not {value!r}")
        if r["delimiter"] == r["quote"]:
            raise SpecError("a CSV's delimiter and quote must differ")
        if not isinstance(r["encoding"], str):
            raise SpecError("a CSV's encoding is a name")
        try:
            name = codecs.lookup(r["encoding"]).name
        except LookupError:
            raise SpecError(f"no encoding is called {r['encoding']!r}") from None
        if name not in _ENCODINGS:
            raise SpecError(f"a CSV's encoding must keep ASCII bytes as they are (utf-8, ascii, latin-1 or cp1252), "
                            f"not {r['encoding']!r}: records are found by their bytes")
        if r["decimal"] not in (".", ","):
            raise SpecError(f"a CSV's decimal is '.' or ',', not {r['decimal']!r}")
        if r["decimal"] == r["delimiter"]:
            raise SpecError(f"a CSV's decimal and delimiter are both {r['decimal']!r}: an unquoted 1{r['decimal']}5 "
                            "would be two cells")
        for name in ("skip_lines", "skip_after_header"):
            if not _plain_int(r[name]) or r[name] < 0:
                raise SpecError(f"a CSV's {self._JSON[name]} is a whole number from 0")
        if not isinstance(r["header"], bool):
            raise SpecError("a CSV's header is true or false")
        if not r["header"] and r["skip_after_header"]:
            raise SpecError("a CSV without a header has no lines after it to skip")
        missing = r["missing"]
        if not isinstance(missing, str) or any(c in missing for c in "\r\n" + r["delimiter"] + r["quote"]):
            raise SpecError("a CSV's missing is text without line ends, delimiters or quotes")

    def resolved(self) -> dict[str, Any]:
        """Every field, defaults filled in."""
        defaults = {"delimiter": ",", "quote": '"', "encoding": "utf-8", "decimal": ".", "skip_lines": 0,
                    "header": True, "skip_after_header": 0, "missing": ""}
        return {name: default if getattr(self, name) is None else getattr(self, name)
                for name, default in defaults.items()}

    def identity_json(self) -> dict[str, Any]:
        r = self.resolved()
        r["encoding"] = codecs.lookup(r["encoding"]).name
        return {self._JSON[name]: value for name, value in r.items()}

    def to_json(self) -> dict[str, Any]:
        return {self._JSON[name]: getattr(self, name) for name in self._JSON if getattr(self, name) is not None}

    @classmethod
    def from_json(cls, obj: Any) -> "CsvFormat":
        _expect_object(obj, "CSV format", set(cls._JSON.values()))
        kinds = {"skip_lines": int, "skip_after_header": int, "header": bool}
        return cls(**{name: _optional(obj, key, kinds.get(name, str), "CSV format") for name, key in cls._JSON.items()})


DEFAULT_FORMAT = CsvFormat()


# --- check ------------------------------------------------------------------


@dataclass(frozen=True)
class CsvBlock:
    rows: int
    end: int  # the byte offset just after the block's last record
    sha256: str  # of the block's bytes

    def __post_init__(self) -> None:
        if not _plain_int(self.rows) or not _plain_int(self.end) or self.end < 0:
            raise SpecError("a CSV block's rows and end are whole numbers")
        object.__setattr__(self, "rows", int(self.rows))
        object.__setattr__(self, "end", int(self.end))
        if not is_sha256(self.sha256):
            raise SpecError("a block's sha256 is 64 lower-case hex digits")


@dataclass(frozen=True)
class CsvCheck:
    """Hashes of the bytes of the fixed 65,536-record blocks a CSV extent
    overlaps, from block `first_block`, which starts at byte `first_start`;
    and of the bytes before the first record, `header` (section 6.1)."""

    first_block: int
    first_start: int
    header: str
    blocks: tuple[CsvBlock, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "blocks", tuple(self.blocks))
        if not _plain_int(self.first_block) or self.first_block < 0:
            raise SpecError("a check's firstBlock is a whole number from 0")
        if not _plain_int(self.first_start) or self.first_start < 0:
            raise SpecError("a check's firstStart is a whole number of bytes from 0")
        object.__setattr__(self, "first_block", int(self.first_block))
        object.__setattr__(self, "first_start", int(self.first_start))
        if not is_sha256(self.header):
            raise SpecError("a CSV check's header is a sha256: 64 lower-case hex digits")
        start = self.first_start
        for index, block in enumerate(self.blocks):
            if not isinstance(block, CsvBlock):
                raise SpecError("a CSV check's blocks are CsvBlocks")
            last = index == len(self.blocks) - 1
            if not (0 < block.rows <= BLOCK_ROWS) or (not last and block.rows != BLOCK_ROWS):
                raise SpecError(f"block {self.first_block + index} of a check has {block.rows} rows; "
                                f"every block but the last has {BLOCK_ROWS}, the last 1 to {BLOCK_ROWS}")
            if block.end <= start:
                raise SpecError(f"block {self.first_block + index} of a check ends at byte {block.end}, "
                                f"not after its start {start}")
            start = block.end

    def bounds(self, number: int) -> tuple[int, int, CsvBlock]:
        """(start byte, end byte, block) of block `number`."""
        index = number - self.first_block
        start = self.first_start if index == 0 else self.blocks[index - 1].end
        return start, self.blocks[index].end, self.blocks[index]

    def identity_json(self) -> dict[str, Any]:
        return {"firstBlock": self.first_block, "firstStart": self.first_start, "header": self.header,
                "blocks": [[b.rows, b.end, b.sha256] for b in self.blocks]}

    def to_json(self) -> dict[str, Any]:
        return {"kind": "blocks", "firstBlock": self.first_block, "firstStart": self.first_start,
                "header": self.header,
                "blocks": [{"rows": b.rows, "end": b.end, "sha256": b.sha256} for b in self.blocks]}

    @classmethod
    def from_json(cls, obj: Any) -> "CsvCheck":
        _expect_object(obj, "CSV check", {"kind", "firstBlock", "firstStart", "header", "blocks"})
        if obj.get("kind") != "blocks":
            raise SpecError(f"a check's kind is 'blocks', not {obj.get('kind')!r}")
        blocks = []
        for entry in _required(obj, "blocks", list, "check"):
            _expect_object(entry, "CSV block", {"rows", "end", "sha256"})
            blocks.append(CsvBlock(_required(entry, "rows", int, "block"), _required(entry, "end", int, "block"),
                                   _required(entry, "sha256", str, "block")))
        return cls(_required(obj, "firstBlock", int, "check"), _required(obj, "firstStart", int, "check"),
                   _required(obj, "header", str, "check"), tuple(blocks))


# --- spec -------------------------------------------------------------------


@dataclass(frozen=True)
class Csv(ArraySpec):
    """One column of a CSV: by its header name (`column`), or by its number
    from 0 in a file without a header (`column_number`). `byte_range` (JSON
    `bytes`) takes the records in that byte range."""

    file: File
    column: str | None = None
    column_number: int | None = None
    format: CsvFormat | None = None
    byte_range: tuple[int, int] | None = None
    check: CsvCheck | None = None
    unit: str | None = None
    origin: str | None = None
    # The folder of the document it was loaded from with confine= (ss.load):
    # its file must lie within it. Not saved, not compared.
    _confined: str | None = dataclasses.field(default=None, compare=False, repr=False)
    kind = "csv"

    def __post_init__(self) -> None:
        object.__setattr__(self, "file", as_file(self.file))
        self._validate_time()
        if self.format is not None and not isinstance(self.format, CsvFormat):
            raise SpecError("format is a CsvFormat")
        header = self.resolved_format()["header"]
        if (self.column is None) == (self.column_number is None):
            raise SpecError("a CSV array names its column or its columnNumber, one of them")
        if self.column is not None:
            if not isinstance(self.column, str):
                raise SpecError("column is a header name")
            if not header:
                raise SpecError("a CSV without a header names its column by columnNumber")
        if self.column_number is not None:
            if not _plain_int(self.column_number) or self.column_number < 0:
                raise SpecError("columnNumber is a whole number from 0")
            if header:
                raise SpecError("a CSV with a header names its column by name")
        if self.byte_range is not None:
            extent = tuple(self.byte_range)
            if len(extent) != 2 or not all(_plain_int(v) for v in extent) or not 0 <= extent[0] <= extent[1]:
                raise SpecError("bytes is (start, end), two whole numbers with 0 <= start <= end")
            object.__setattr__(self, "byte_range", (int(extent[0]), int(extent[1])))
        if self.check is not None:
            if not isinstance(self.check, CsvCheck):
                raise SpecError("a CSV array's check is a CsvCheck")
            if self.byte_range is None:
                raise SpecError("a check needs bytes: the extent it covers")
            start, end = self.byte_range
            check = self.check
            if check.first_start > start:
                raise SpecError(f"the check's first block starts at byte {check.first_start}, after the extent's "
                                f"start {start}")
            if end > start:
                if not check.blocks or check.blocks[-1].end != end:
                    raise SpecError(f"the check's blocks must end where the extent ends, at byte {end}")
                if check.blocks[0].end <= start:
                    raise SpecError("the check's first block must hold the extent's first record")
            elif check.blocks:
                raise SpecError("an empty extent's check has no blocks")
        _all_safe(self.to_json(), "csv array")

    def resolved_format(self) -> dict[str, Any]:
        return (self.format or DEFAULT_FORMAT).resolved()

    def _has_extent(self) -> bool:
        return self.byte_range is not None

    def _bundle_end(self) -> int | None:
        assert self.byte_range is not None
        return self.byte_range[1]

    def _extent_json(self) -> dict[str, Any]:
        return {"bytes": list(self.byte_range)} if self.byte_range is not None else {}

    def _selection_json(self) -> dict[str, Any]:
        obj: dict[str, Any] = {"column": self.column} if self.column is not None else {"columnNumber": self.column_number}
        if self.format is not None and self.format.to_json():
            obj["format"] = self.format.to_json()
        return {**obj, **self._time_json()}

    def _identity_selection(self) -> dict[str, Any]:
        obj: dict[str, Any] = {"column": self.column} if self.column is not None else {"columnNumber": self.column_number}
        obj["format"] = (self.format or DEFAULT_FORMAT).identity_json()
        return {**obj, **self._time_json()}

    def _read_selection(self) -> dict[str, Any]:
        return self._identity_selection()

    def _make_core(self, path: str) -> _Core:
        return _CsvCore(self, path, None, False)

    def _read_as(self, dtype: str | None, nullable: bool) -> dict[str, Any] | None:
        # A CSV holds text: no type, and categories (strings at level 1), are text.
        return super()._read_as("text" if dtype in (None, "category") else dtype, nullable)

    def open(self, dtype: str | None = None, *, nullable: bool = False,
             share: "CsvShare | None" = None) -> ArrayReader | StringReader:
        """A reader of the column: its text, or with `dtype` (one of
        `DATA_TYPES`) each cell parsed as that type (section 5.3). `nullable`
        allows empty cells where the type otherwise raises. Readers given
        one `share` read their file once between them: give it only to
        columns of one file, format, byte range and check."""
        _check_type(dtype, nullable)
        core = _CsvCore(self, self._local_path(), self._counted_type(dtype), nullable, share)
        return StringReader(core) if core.strings else ArrayReader(core)


def _csv_from_json(obj: dict[str, Any], file: File) -> Csv:
    extent = obj.get("bytes")
    if extent is not None and not (isinstance(extent, list) and len(extent) == 2
                                   and all(isinstance(v, int) and not isinstance(v, bool) for v in extent)):
        raise SpecError("csv array: 'bytes' is [start, end]")
    return Csv(file, column=_optional(obj, "column", str, "csv array"),
                     column_number=_optional(obj, "columnNumber", int, "csv array"),
                     format=CsvFormat.from_json(obj["format"]) if obj.get("format") is not None else None,
                     byte_range=tuple(extent) if extent is not None else None,
                     check=CsvCheck.from_json(obj["check"]) if obj.get("check") is not None else None,
                     **time_from_json(obj, "csv array"))


_KINDS["csv"] = ({"column", "columnNumber", "format", "bytes", "unit", "origin"}, _csv_from_json)


# --- records ----------------------------------------------------------------


def _record_ends(data: bytes, quote: int, odd: bool) -> tuple[np.ndarray, bool]:
    """Offsets just after each line end in `data` that ends a record (one
    outside quotes), and whether `data` ends inside quotes. `odd`: whether it
    starts inside them."""
    if data.find(bytes([quote])) < 0:
        ends = np.flatnonzero(np.frombuffer(data, dtype=np.uint8) == 10) + 1
        return (ends, odd) if not odd or ends.size == 0 else (np.empty(0, dtype=np.intp), odd)
    raw = np.frombuffer(data, dtype=np.uint8)
    inside = np.bitwise_xor.accumulate((raw == quote).view(np.uint8))
    if odd:
        inside ^= 1
    ends = np.flatnonzero((raw == 10) & (inside == 0)) + 1
    return ends, bool(inside[-1])


class _RecordError(Exception):
    def __init__(self, record: int, message: str) -> None:
        super().__init__(message)
        self.record = record


class _Parser:
    """Splits records into cells: a string, or None for an unquoted empty
    cell or the format's `missing` text (no value)."""

    def __init__(self, fmt: dict[str, Any]) -> None:
        self.delimiter = fmt["delimiter"]
        self.quote = fmt["quote"]
        self.quote_byte = ord(self.quote)
        self.encoding = codecs.lookup(fmt["encoding"]).name
        self.missing = fmt["missing"]
        q, d = re.escape(self.quote), re.escape(self.delimiter)
        self._quoted = re.compile(f"{q}((?:[^{q}]|{q}{q})*){q}", re.S)

    def _cell(self, text: str) -> str | None:
        return None if text == "" or text == self.missing else text

    @staticmethod
    def _literal(text: str) -> str:
        return text

    def _split_quoted(self, record: str, index: int, cell: Any = None) -> list[str | None]:
        cell = cell or self._cell
        q, d = self.quote, self.delimiter
        cells: list[str | None] = []
        pos, n = 0, len(record)
        while True:
            if record.startswith(q, pos):
                match = self._quoted.match(record, pos)
                if match is None:
                    raise _RecordError(index, "a quoted cell is not closed")
                cells.append(match.group(1).replace(q + q, q))
                pos = match.end()
            else:
                stop = record.find(d, pos)
                stop = n if stop < 0 else stop
                text = record[pos:stop]
                if q in text:
                    raise _RecordError(index, f"a quote inside an unquoted cell: {text!r}")
                cells.append(cell(text))
                pos = stop
            if pos == n:
                return cells
            if record[pos] != d:
                raise _RecordError(index, "text after a closing quote")
            pos += 1

    def records(self, data: bytes, literal: bool = False) -> tuple[list[list[str | None]], bool]:
        """The cells of each record in `data` (whole records, the last
        perhaps without its line end), and whether they are raw: as written,
        with no value not yet told apart (no cell was quoted). `literal`:
        every cell is text as written (a header). An empty line raises."""
        if not data:
            return [], False
        cell = self._literal if literal else self._cell
        if data.find(bytes([self.quote_byte])) < 0:
            text = data.decode(self.encoding)
            if "\r" in text:
                text = text.replace("\r\n", "\n")  # unquoted, \r\n is only ever a line end
            lines = text.split("\n")
            if lines[-1] == "":
                lines.pop()
            if "" in lines:
                raise _RecordError(lines.index(""), "is an empty line")
            d = self.delimiter
            return [line.split(d) for line in lines], not literal
        ends, _ = _record_ends(data, self.quote_byte, False)
        bounds = [0, *ends.tolist()]
        if bounds[-1] < len(data):
            bounds.append(len(data))
        out = []
        for index, (start, end) in enumerate(zip(bounds, bounds[1:])):
            record = data[start:end].decode(self.encoding)
            if record.endswith("\n"):
                record = record[:-2] if record.endswith("\r\n") else record[:-1]
            if record == "":
                raise _RecordError(index, "is an empty line")
            if self.quote not in record:
                out.append([cell(text) for text in record.split(self.delimiter)])
            else:
                out.append(self._split_quoted(record, index, cell))
        return out, False

    def cells(self, data: bytes, fields: int) -> list[str] | None:
        """Raw cells of records with no quotes, each of `fields` cells, one
        record after another (column i is `[i::fields]`): found with one
        split of the whole block. None if `data` has quotes (use `records`).
        A record of another length raises _RecordError."""
        if data.find(bytes([self.quote_byte])) >= 0:
            return None
        if not data:
            return []
        raw = np.frombuffer(data, dtype=np.uint8)
        ends = np.flatnonzero(raw == 10) + 1
        if ends.size == 0 or ends[-1] != len(data):
            ends = np.append(ends, len(data))
        starts = np.concatenate([[0], ends[:-1]])
        delimiters = np.flatnonzero(raw == ord(self.delimiter))
        counts = np.searchsorted(delimiters, ends) - np.searchsorted(delimiters, starts)
        if (counts != fields - 1).any():
            row = int(np.argmax(counts != fields - 1))
            raise _RecordError(row, f"has {int(counts[row]) + 1} cells, not the {fields} expected")
        text = data.decode(self.encoding)
        if "\r" in text:
            text = text.replace("\r\n", "\n")
        if text.endswith("\n"):
            text = text[:-1]
        if fields == 1:
            cells = text.split("\n")
            if "" in cells:  # with one column, an empty line still raises
                raise _RecordError(cells.index(""), "is an empty line")
            return cells
        return text.replace("\n", self.delimiter).split(self.delimiter)

    def no_value(self, cells: list[str | None]) -> list[str | None]:
        """Raw cells with no value made None."""
        if self.missing == "":
            return [cell or None for cell in cells]
        missing = self.missing
        return [None if not cell or cell == missing else cell for cell in cells]


# --- cells to values --------------------------------------------------------

_NUMBER = r"[+-]?(?:\d+(?:{d}\d*)?|{d}\d+)(?:[eE][+-]?\d+)?"
# Digits are ASCII only (re.ASCII): Python would also take ١٢ or １２.
_SPECIAL = re.compile(r"[+-]?(?:inf|nan)", re.I | re.ASCII)
_INTEGER = re.compile(r"[+-]?\d+", re.ASCII)
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)
_DATETIME = re.compile(r"(\d{4}-\d{2}-\d{2})[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,9}))?)?"
                       r"(Z|[+-]\d{2}(?::?\d{2})?)", re.ASCII)
_PERIOD = re.compile(r"(\d{4})(?:-(\d{2})(?:-(\d{2}))?|-W(\d{2})|-Q([1-4]))?", re.ASCII)


def _period_exists(text: str) -> bool:
    match = _PERIOD.fullmatch(text)
    if match is None:
        return False
    year, month, day, week, _quarter = match.groups()
    try:
        if day is not None:
            datetime.date(int(year), int(month), int(day))
        elif month is not None:
            return 1 <= int(month) <= 12
        elif week is not None:
            datetime.date.fromisocalendar(int(year), int(week), 1)
    except ValueError:
        return False
    return True

_ONE_NUMBER: dict[str, re.Pattern[str]] = {}


def _one_number(decimal: str) -> re.Pattern[str]:
    """Matches a number, inf or nan."""
    if decimal not in _ONE_NUMBER:
        _ONE_NUMBER[decimal] = re.compile(
            "(?:" + _NUMBER.format(d=re.escape(decimal)) + r"|[+-]?(?:[iI][nN][fF]|[nN][aA][nN]))", re.ASCII)
    return _ONE_NUMBER[decimal]


_NUMPY = {"double": np.dtype(np.float64), "integer": np.dtype(np.int64), "natural": np.dtype(np.int64),
          "boolean": np.dtype(np.uint8), "date": np.dtype("datetime64[D]"), "datetime": np.dtype("datetime64[ns]")}


def _type_of(dtype: str | None, nullable: bool) -> np.dtype:
    """What a column of `dtype` is given out as."""
    if dtype is None or dtype in _STRING_TYPES:
        return np.dtype(object)
    if nullable and dtype in ("integer", "natural", "boolean"):
        return np.dtype(np.float64)  # NaN for no value
    return _NUMPY[dtype]


class _CellError(Exception):
    def __init__(self, record: int, message: str) -> None:
        super().__init__(message)
        self.record = record


def _convert(cells: list[str | None], dtype: str | None, nullable: bool, decimal: str) -> np.ndarray:
    """The cells as values of `dtype`, or _CellError naming the first bad one."""

    def bad(index: int, what: str) -> _CellError:
        cell = cells[index]
        if cell is None:
            return _CellError(index, f"has no value, and the column is not nullable")
        return _CellError(index, f"{cell!r} is not {what}")

    def missing_allowed(index: int) -> None:
        if not nullable:
            raise bad(index, "")

    if dtype is None or dtype == "text" or dtype == "category":
        if dtype is not None and not nullable and None in cells:
            raise bad(cells.index(None), "")
        return np.asarray(cells, dtype=object) if cells else np.empty(0, dtype=object)
    if dtype == "calendarPeriod":
        for index, cell in enumerate(cells):
            if cell is None:
                missing_allowed(index)
            elif not _period_exists(cell):
                raise bad(index, "a calendar period that exists (2024-01-15, 2024-W03, 2024-01, 2024-Q1 or 2024)")
        return np.asarray(cells, dtype=object) if cells else np.empty(0, dtype=object)
    if dtype == "double":
        texts = ["nan" if cell is None else cell for cell in cells]
        if all(map(_one_number(decimal).fullmatch, texts)):  # else find the bad cell, below
            if decimal == ",":
                texts = [text.replace(",", ".") for text in texts]
            return np.array(texts, dtype=np.float64) if texts else np.empty(0, dtype=np.float64)
        number = re.compile(_NUMBER.format(d=re.escape(decimal)), re.ASCII)
        texts = []
        for index, cell in enumerate(cells):
            if cell is None:
                texts.append("nan")
            elif number.fullmatch(cell):
                texts.append(cell.replace(",", ".") if decimal == "," else cell)
            elif _SPECIAL.fullmatch(cell):
                texts.append(cell)
            else:
                raise bad(index, "a number")
        return np.array(texts, dtype=np.float64) if texts else np.empty(0, dtype=np.float64)
    if dtype in ("integer", "natural") and not nullable and None not in cells and cells \
            and all(map(_INTEGER.fullmatch, cells)) and max(map(len, cells)) <= 18:
        out = np.array(cells, dtype=np.int64)  # 18 digits always fit
        if dtype == "natural" and out.min() < 0:
            raise _CellError(int(np.argmax(out < 0)), f"{cells[int(np.argmax(out < 0))]!r} is not a whole number from 0")
        return out
    if dtype in ("integer", "natural"):
        out = np.empty(len(cells), dtype=np.float64 if nullable else np.int64)
        for index, cell in enumerate(cells):
            if cell is None:
                missing_allowed(index)
                out[index] = np.nan
                continue
            if not _INTEGER.fullmatch(cell):
                raise bad(index, "a whole number")
            value = int(cell)
            if dtype == "natural" and value < 0:
                raise bad(index, "a whole number from 0")
            if nullable and abs(value) > 2**53:
                raise bad(index, "a whole number a nullable column can hold exactly (it is beyond 2^53)")
            if not -(2**63) <= value < 2**63:
                raise bad(index, "a whole number that fits in 64 bits")
            out[index] = value
        return out
    if dtype == "boolean":
        out = np.empty(len(cells), dtype=np.float64 if nullable else np.uint8)
        for index, cell in enumerate(cells):
            if cell is None:
                missing_allowed(index)
                out[index] = np.nan
                continue
            lower = cell.lower()
            if lower not in ("true", "false"):
                raise bad(index, "true or false")
            out[index] = lower == "true"
        return out
    if dtype == "date":
        out = np.empty(len(cells), dtype="datetime64[D]")
        for index, cell in enumerate(cells):
            if cell is None:
                missing_allowed(index)
                out[index] = np.datetime64("NaT")
                continue
            if not _DATE.fullmatch(cell):
                raise bad(index, "a date (2024-01-15)")
            try:
                out[index] = np.datetime64(cell, "D")
            except ValueError:
                raise bad(index, "a date that exists") from None
        return out
    if dtype == "datetime":
        out = np.empty(len(cells), dtype="datetime64[ns]")
        for index, cell in enumerate(cells):
            if cell is None:
                missing_allowed(index)
                out[index] = np.datetime64("NaT")
                continue
            match = _DATETIME.fullmatch(cell)
            if match is None:
                raise bad(index, "a date and time with Z or an offset (2024-01-15T09:30:00Z)")
            day, hour, minute, second, fraction, zone = match.groups()
            if int(hour) > 23 or int(minute) > 59 or int(second or 0) > 59:
                raise bad(index, "a time that exists (a leap second is not)")
            try:
                # Whole seconds first: numpy wraps nanoseconds silently.
                seconds = int(np.datetime64(f"{day}T{hour}:{minute}:{second or '00'}", "s").astype(np.int64))
            except ValueError:
                raise bad(index, "a date that exists") from None
            nanoseconds = int((fraction or "").ljust(9, "0"))
            offset = 0
            if zone != "Z":
                digits = zone[1:].replace(":", "")
                hours, minutes = int(digits[:2]), int(digits[2:] or 0)
                if hours > 23 or minutes > 59:
                    raise bad(index, "a date and time with a valid offset")
                offset = (1 if zone[0] == "+" else -1) * (hours * 60 + minutes) * 60 * 10**9
            total = seconds * 10**9 + nanoseconds - offset
            if not -(2**63) < total < 2**63:
                raise bad(index, "a moment nanoseconds since 1970 can hold (1678 to 2261)")
            out[index] = np.datetime64(total, "ns")
        return out
    raise AssertionError(dtype)


# --- reader -----------------------------------------------------------------


class CsvShare:
    """What the readers of several columns of one CSV (one file, format,
    byte range and check) share, so the file is read once for all of them
    (section 7.4): one file handle, its record index, and each block read,
    verified and split into cells once. Each column takes its own cells and
    converts only them. Blocks are kept within the same 32 MB as a reader's
    (section 6.2)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._handle: Any = None
        self._users = 0
        self._scan: dict[str, Any] | None = None
        self._state: Any = None  # an unchecked file's stat, as the first reader opened it
        self._splits: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._bytes = 0

    def open(self, path: str) -> Any:
        """The file handle the columns share, opened by the first of them
        and closed when the last lets it go (`release`)."""
        with self._lock:
            if self._handle is None:
                self._handle = open(path, "rb")
            self._users += 1
            return self._handle

    def release(self) -> None:
        with self._lock:
            self._users -= 1
            if self._users == 0:
                handle, self._handle = self._handle, None
                handle.close()

    def claim(self, state: Any, where: str) -> None:
        """Every reader of an unchecked file must find it as the first did:
        what is shared came from the file as it was then."""
        with self._lock:
            if self._state is None:
                self._state = state
            elif state != self._state:
                raise SourceChangedError(f"{where} has changed since another of its columns was opened: what they "
                                         "share no longer describes it")

    def scan(self, compute: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        with self._lock:
            if self._scan is None:
                self._scan = compute()
            return self._scan

    def split(self, number: int, compute: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        with self._lock:
            found = self._splits.get(number)
            if found is not None:
                self._splits.move_to_end(number)
                return found
            found = compute()
            self._splits[number] = found
            self._bytes += found["bytes"]
            while self._bytes > _KEPT_BYTES and len(self._splits) > 1:
                _, dropped = self._splits.popitem(last=False)
                self._bytes -= dropped["bytes"]
            return found


class _IncompleteHeader(SourceChangedError):
    """A CSV's header lines are not all there yet: a file still being
    started (section 9)."""


def _parse_header(path: str, data: bytes, size: int, fmt: dict[str, Any],
                  parser: _Parser) -> tuple[int, list[str] | None]:
    """(the offset of the first record, the header's names or None), from
    the file's first bytes `data` (up to 16 MB) of its `size`; raises
    _IncompleteHeader if the header lines are not all there yet."""
    pos = 3 if parser.encoding == "utf-8" and data.startswith(_BOM) else 0

    def skip_lines(count: int, what: str) -> None:
        nonlocal pos
        for _ in range(count):
            stop = data.find(b"\n", pos)
            if stop < 0:
                raise _IncompleteHeader(f"{path} ends before its {what} ({count} lines)")
            pos = stop + 1

    skip_lines(fmt["skip_lines"], "lines before the header")
    names = None
    if fmt["header"]:
        ends, _ = _record_ends(data[pos:], parser.quote_byte, False)
        if ends.size == 0:
            if len(data) < size:
                raise SourceChangedError(f"{path}'s header line has no line end within 16 MB")
            raise _IncompleteHeader(f"{path}'s header line has no line end")
        line = data[pos:pos + int(ends[0])]
        try:
            (names,), _ = parser.records(line, literal=True)
        except (_RecordError, UnicodeDecodeError) as error:
            raise SourceChangedError(f"{path}'s header cannot be read: {error}") from None
        names = ["" if name is None else name for name in names]
        pos += int(ends[0])
        skip_lines(fmt["skip_after_header"], "lines after the header")
    return pos, names


def read_header(path: str, format: CsvFormat | None) -> tuple[int, list[str] | None]:
    """(the offset of a CSV's first record, its header's names or None if it
    has no header). Raises _IncompleteHeader (a SourceChangedError) if its
    header lines are not all there."""
    fmt = (format or DEFAULT_FORMAT).resolved()
    try:
        with open(path, "rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            data = handle.read(min(size, _HEADER_LIMIT))
    except OSError as error:
        raise _os_error(path, error, "read") from error
    return _parse_header(path, data, size, fmt, _Parser(fmt))


def column_index(path: str, names: list[str], column: str) -> int:
    """Where a header names `column`, exactly once, or SourceChangedError."""
    matches = [i for i, name in enumerate(names) if name == column]
    if not matches:
        raise SourceChangedError(f"{path} has no column {column!r}; its header names "
                                 f"{', '.join(repr(n) for n in names)}")
    if len(matches) > 1:
        raise SourceChangedError(f"{path} names the column {column!r} {len(matches)} times")
    return matches[0]


class _CsvCore(_Core):
    """Reads one column of a CSV: rows are the file's records after its
    header; block k is records 65,536·k onwards."""

    def __init__(self, spec: Csv, path: str, dtype: str | None, nullable: bool,
                 share: CsvShare | None = None) -> None:
        self._share = share
        # Numbers counting units from an origin (section 7.2) are parsed as
        # numbers, then made datetimes.
        self._counted = getattr(spec, "unit", None) is not None
        self._as = "double" if self._counted else dtype
        self._nullable = nullable
        self.strings = dtype is None or dtype in _STRING_TYPES
        self.stored_dtype = _type_of(dtype, nullable)
        self._format = spec.resolved_format()
        self._parser = _Parser(self._format)
        # Unchecked reads keep the last blocks they parsed, so reading in
        # small pieces parses each block once; checked reads keep theirs
        # verified (arrays._Core._kept).
        self._parsed: dict[int, np.ndarray] = {}
        super().__init__(spec, path)
        if share is not None and spec.check is None:
            try:
                share.claim(self._opened, self.path)
            except BaseException:
                self.close()
                raise

    @property
    def dtype(self) -> np.dtype:
        return self.stored_dtype

    def _typed(self, values: np.ndarray, row: int) -> np.ndarray:
        return values  # cells are parsed as their type when a block is read

    def _where(self) -> str:
        spec = self.spec
        return f"{self.path}[{spec.column!r}]" if spec.column is not None else f"{self.path}[{spec.column_number}]"

    def _pread(self, start: int, end: int) -> bytes:
        buffer = bytearray(end - start)
        got = _pread_into(self._handle, buffer, start)
        if got != end - start:
            raise SourceChangedError(f"{self.path} ends at byte {start + got}, before byte {end} the spec reads")
        return bytes(buffer)

    # -- opening

    def _open(self) -> None:
        self._handle = open(self.path, "rb") if self._share is None else self._share.open(self.path)
        self._size = os.fstat(self._handle.fileno()).st_size
        self._header_end, names = self._read_header()
        spec = self.spec
        if names is not None:
            self._index = column_index(self.path, names, spec.column)
            self._fields: int | None = len(names)
        else:
            self._index = spec.column_number
            self._fields = None  # the first record's count, once it is read
        check = spec.check
        if check is not None:
            header = hashlib.sha256(self._pread(0, self._header_end)).hexdigest()
            if header != check.header:
                raise SourceChangedError(f"{self.path}'s header (its first {self._header_end} bytes) is not what "
                                         "its check says")
            if check.first_block == 0 and check.first_start != self._header_end:
                raise SourceChangedError(f"{self.path}'s first record starts at byte {self._header_end}, not at "
                                         f"{check.first_start} as its check says")
            self._byte_end = spec.byte_range[1]
            if self._size < self._byte_end:
                raise SourceChangedError(f"{self.path} is {self._size} bytes, short of the {self._byte_end} the "
                                         "spec reads")
        else:
            self._scan()
        # An extent whose last record has no line end may have caught that
        # record half-written: the file must then not grow (section 5.2).
        start = spec.byte_range[0] if spec.byte_range is not None else self._header_end
        self._open_ended = self._byte_end > start and self._pread(self._byte_end - 1, self._byte_end) != b"\n"
        if self._open_ended and self._size != self._byte_end:
            raise SourceChangedError(self._grew_message())
        self.file_rows = 0  # not used: the extent is the records'

    def _read_header(self) -> tuple[int, list[str] | None]:
        """(the offset of the first record, the header's names or None)."""
        return _parse_header(self.path, self._pread(0, min(self._size, _HEADER_LIMIT)), self._size, self._format,
                             self._parser)

    def _scan(self) -> None:
        """Finds every record of an unchecked file, from the header to the
        extent's end: the in-memory row index (section 6.4); once for all
        the columns that share it."""
        found = self._share.scan(self._find_records) if self._share is not None else self._find_records()
        self._starts = found["starts"]
        self._rows = found["rows"]
        self._byte_start, self._byte_end = found["byte_start"], found["byte_end"]
        self._row_start = found["row_start"]

    def _find_records(self) -> dict[str, Any]:
        spec = self.spec
        start = self._header_end
        end = spec.byte_range[1] if spec.byte_range is not None else self._size
        target = spec.byte_range[0] if spec.byte_range is not None else start
        if end > self._size:
            raise SourceChangedError(f"{self.path} is {self._size} bytes, short of the {end} the spec reads")
        if target < start:
            raise SourceChangedError(f"the bytes the spec reads start at {target}, inside {self.path}'s header "
                                     f"(which ends at {start})")
        block_starts = [start]
        count = 0
        last_end = start
        target_row = 0 if target == start else None
        odd = False
        pos = start
        while pos < end:
            data = self._pread(pos, min(pos + _SCAN_BYTES, end))
            ends, odd = _record_ends(data, self._parser.quote_byte, odd)
            ends = ends + pos
            if ends.size:
                if target_row is None and pos < target <= int(ends[-1]):
                    at = int(np.searchsorted(ends, target))
                    if at < ends.size and int(ends[at]) == target:
                        target_row = count + at + 1
                numbers = count + np.arange(1, ends.size + 1)
                block_starts.extend(ends[numbers % BLOCK_ROWS == 0].tolist())
                count += int(ends.size)
                last_end = int(ends[-1])
            pos += len(data)
        if odd:
            raise SourceChangedError(f"{self.path}, line {self._line_at(last_end)}: a quote is not closed before "
                                     "the end of the file (or of the bytes the spec reads)")
        if last_end < end:
            if end != self._size:
                raise SourceChangedError(f"the bytes the spec reads end at {end}, inside a record of {self.path}")
            count += 1  # a last record without its line end
        elif block_starts[-1] == end and len(block_starts) > 1:
            block_starts.pop()  # a block boundary at the very end starts nothing
        if target_row is None and target == end:
            target_row = count
        if target_row is None:
            raise SourceChangedError(f"the bytes the spec reads start at {target}, which is not the start of a "
                                     f"record of {self.path}")
        return {"starts": block_starts, "rows": count, "byte_start": target, "byte_end": end,
                "row_start": target_row}

    def _bounds(self, number: int) -> tuple[int, int, int]:
        """(start byte, end byte, rows) of block `number`."""
        check = self.spec.check
        if check is not None:
            start, end, block = check.bounds(number)
            return start, end, block.rows
        start = self._starts[number]
        end = self._starts[number + 1] if number + 1 < len(self._starts) else self._byte_end
        rows = min(BLOCK_ROWS, self._rows - number * BLOCK_ROWS)
        return start, end, rows

    def _extent(self) -> tuple[int, int]:
        spec = self.spec
        check = spec.check
        if check is None:
            return self._row_start, self._rows
        start, end = spec.byte_range
        first_row = check.first_block * BLOCK_ROWS
        if end == start:
            if start != check.first_start:  # confirm it is a record start, from the block's start
                ends, odd = _record_ends(self._pread(check.first_start, start), self._parser.quote_byte, False)
                if odd or not ends.size or int(ends[-1]) != start - check.first_start:
                    raise SourceChangedError(f"the bytes the spec reads start at {start}, which is not the start "
                                             f"of a record of {self.path}")
            return first_row, first_row
        rows = sum(block.rows for block in check.blocks)
        if start == check.first_start:
            return first_row, first_row + rows
        # The extent's first record: found by parsing the block holding it,
        # which is read and verified anyway (section 5.2).
        self._block(check.first_block)
        starts, self._first_starts = self._first_starts, None
        at = int(np.searchsorted(starts, start))
        if at == starts.size or int(starts[at]) != start:
            raise SourceChangedError(f"the bytes the spec reads start at {start}, which is not the start of a "
                                     f"record of {self.path}")
        return first_row + at, first_row + rows

    def _extent_json(self) -> dict[str, Any]:
        spec = self.spec
        if spec.byte_range is not None:
            return {"bytes": list(spec.byte_range)}
        return {"bytes": [self._byte_start, self._byte_end]}

    def _read_as(self) -> dict[str, Any] | None:
        return self.spec._read_as("datetime" if self._counted else self._as, self._nullable)

    def _grew_message(self) -> str:
        return (f"{self.path} has grown past byte {self._byte_end}, where the spec's last record ends without a "
                "line end: that record may have been half-written")

    def _holds(self, end: int) -> bool:
        size = os.fstat(self._handle.fileno()).st_size
        if self._open_ended and size != self._byte_end:
            raise SourceChangedError(self._grew_message())
        return size >= self._byte_end

    # -- reading

    def _split(self, number: int, data: bytes, start: int, rows: int) -> dict[str, Any]:
        """A block's cells, every column: one split of the whole block when
        it has no quotes ("flat", `fields` cells a record), record by record
        when it has ("records"). Raises _RecordError for a record of another
        length."""
        if rows == 0:
            return {"flat": [], "records": None, "raw": False, "bytes": 0, "fields": self._fields}
        if self._fields is None:  # no header: the first record says how many cells
            self._fields = len(self._first_record())
        fields = self._fields
        flat = self._parser.cells(data, fields)
        if flat is not None:
            count = len(flat) // fields
            found = {"flat": flat, "records": None, "raw": True, "bytes": len(data) * 2, "fields": fields}
        else:
            records, raw = self._parser.records(data)
            bad = next((row for row, cells in enumerate(records) if len(cells) != fields), None)
            if bad is not None:
                raise _RecordError(bad, f"has {len(records[bad])} cells, not the {fields} expected")
            count = len(records)
            found = {"flat": None, "records": records, "raw": raw, "bytes": len(data) * 2, "fields": fields}
        if count != rows:
            raise SourceChangedError(f"block {number} of {self.path} holds {count} records, not {rows}: the file "
                                     "has changed")
        return found

    def _parse_block(self, split: dict[str, Any], rows: int) -> np.ndarray:
        """The column's values in a split block: its own cells, converted."""
        if rows == 0:
            return _convert([], self._as, self._nullable, self._format["decimal"])
        if self._fields is None:  # split by another reader of the file
            self._fields = split["fields"]
        fields, index = self._fields, self._index
        if index >= fields:
            raise SourceChangedError(f"{self.path} has {fields} columns; no column {index}")
        if split["flat"] is not None:
            column = split["flat"][index::fields]
        else:
            column = [cells[index] for cells in split["records"]]
        if split["raw"]:
            column = self._parser.no_value(column)
        return _convert(column, self._as, self._nullable, self._format["decimal"])

    def _first_record(self) -> list[str | None]:
        """The file's first record, which says how many cells a record of a
        file without a header has. Whichever block is read first, the count
        is the same, so a read raises or not the same way in every reader;
        it never changes the values given."""
        start = self._header_end
        data = self._pread(start, min(self._size, start + _HEADER_LIMIT))
        ends, _ = _record_ends(data, self._parser.quote_byte, False)
        return self._parser.records(data[:int(ends[0])] if ends.size else data)[0][0]

    def _line_at(self, offset: int) -> int:
        """The line number, from 1, of the line starting at byte `offset`."""
        lines, pos = 1, 0
        while pos < offset:
            chunk = self._pread(pos, min(pos + _SCAN_BYTES, offset))
            lines += chunk.count(b"\n")
            pos += len(chunk)
        return lines

    def _line_of(self, start: int, data: bytes, record: int) -> int:
        """The line number, from 1, of record `record` of a block at byte `start`."""
        ends, _ = _record_ends(data, self._parser.quote_byte, False)
        offset = 0 if record == 0 else int(ends[record - 1])
        return self._line_at(start) + data[:offset].count(b"\n")

    def _load(self, number: int, verify: bool) -> np.ndarray:
        """Block `number`'s values: read, verified when `verify`, split (once
        for every column sharing the file) and converted."""
        start, end, rows = self._bounds(number)
        try:
            if self._share is None:
                found = self._read_block(number, verify)
            else:
                found = self._share.split(number, lambda: self._read_block(number, verify))
            if verify and number == self.spec.check.first_block and not hasattr(self, "extent"):
                self._first_starts = found["first_starts"]
            values = self._parse_block(found, rows)
            if self._counted:
                return counted_moments(values, self.spec.unit, self.spec.origin, self._nullable, self._where(),
                                       number * BLOCK_ROWS)
            return values
        except UnicodeDecodeError as error:
            raise SourceChangedError(f"{self.path}, block {number}: not {self._parser.encoding} text: "
                                     f"{error}") from None
        except (_RecordError, _CellError) as error:
            line = self._line_of(start, self._pread(start, end), error.record)
            if isinstance(error, _RecordError):
                raise SourceChangedError(f"{self.path}, line {line}: the record {error}") from None
            spec = self.spec
            column = repr(spec.column) if spec.column is not None else f"number {spec.column_number}"
            raise SourceChangedError(f"{self.path}, line {line}, column {column}: {error}") from None

    def _read_block(self, number: int, verify: bool) -> dict[str, Any]:
        """A block read, verified when `verify`, and split into cells."""
        start, end, rows = self._bounds(number)
        data = self._pread(start, end)
        first_starts = None
        if verify:
            if hashlib.sha256(data).hexdigest() != self.spec.check.bounds(number)[2].sha256:
                raise SourceChangedError(f"block {number} of {self.path} (bytes {start} to {end}) is not what its "
                                         "check says")
            if number == self.spec.check.first_block:
                ends, _ = _record_ends(data, self._parser.quote_byte, False)
                first_starts = np.concatenate([[start], ends[ends < len(data)] + start])
        found = self._split(number, data, start, rows)
        found["first_starts"] = first_starts
        return found

    def _fetch_verified(self, number: int) -> np.ndarray:
        return self._load(number, True)

    def _read_file(self, start: int, end: int) -> np.ndarray:
        if end <= start:
            return np.empty(0, dtype=self.stored_dtype)
        pieces = []
        for number in range(start // BLOCK_ROWS, (end - 1) // BLOCK_ROWS + 1):
            values = self._parsed.get(number)
            if values is None:
                values = self._load(number, False)
                values.flags.writeable = False
                if len(self._parsed) >= 2:
                    self._parsed.pop(next(iter(self._parsed)))
                self._parsed[number] = values
            first = number * BLOCK_ROWS
            pieces.append(values[max(start, first) - first:min(end, first + len(values)) - first])
        return pieces[0].copy() if len(pieces) == 1 else np.concatenate(pieces)

    def make_check(self) -> dict[str, Any]:
        first_row, end_row = self.extent
        first = first_row // BLOCK_ROWS
        blocks = []
        if end_row > first_row:
            for number in range(first, (end_row - 1) // BLOCK_ROWS + 1):
                start, end, rows = self._bounds(number)
                blocks.append(CsvBlock(rows, end, hashlib.sha256(self._pread(start, end)).hexdigest()))
        first_start = self._bounds(first)[0] if first < len(self._starts) else self._byte_start
        header = hashlib.sha256(self._pread(0, self._header_end)).hexdigest()
        return {"byte_range": (self._byte_start, self._byte_end),
                "check": CsvCheck(first, first_start, header, tuple(blocks))}

    def _close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle is not None:
            self._handle = None
            if self._share is None:
                handle.close()
            else:
                self._share.release()

