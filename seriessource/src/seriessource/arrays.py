"""Level 1: how to pull one 1-D array out of a file (doc/seriessource.md, sections 5 and 6).

Kinds built so far: `Hdf5`, `Npy` and `Raw`. Each is a value: made once,
never changed. `open()` gives a reader (an `ArraySource`, or a
`StringSource` for strings); `checked()` gives the same spec with block
checks and an extent; `to_json()` and `array_from_json()` are its one JSON
form; `identity()` names what it holds.
"""

from __future__ import annotations

import dataclasses
import json
import os
import stat
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, Iterator, Mapping, Protocol, runtime_checkable

import numpy as np

from . import fetching as _fetching
from .canonical import digest
from .errors import Error, SourceChangedError, SourceMissingError, SpecError
from .files import File, FilePattern, Path, SelfFile, Url, as_file, file_from_json, file_to_json
from .hashing import BLOCK_ROWS, hash_values, type_name


@runtime_checkable
class ArraySource(Protocol):
    """Disk-backed, random-seek 1-D numeric array data (as lightspeed's)."""

    @property
    def length(self) -> int: ...

    @property
    def dtype(self) -> np.dtype: ...

    def read_range(self, start: int, end: int) -> np.ndarray: ...

    def iter_blocks(self, block_size: int) -> Iterator[np.ndarray]:
        """Sequential streaming pass over the whole array, in order."""
        ...

    def close(self) -> None: ...


@runtime_checkable
class StringSource(Protocol):
    """Disk-backed 1-D array of strings."""

    @property
    def length(self) -> int: ...

    def read_strings(self, start: int, end: int) -> np.ndarray: ...

    def close(self) -> None: ...


# --- checks -----------------------------------------------------------------

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _plain_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


@dataclass(frozen=True)
class Block:
    rows: int
    sha256: str

    def __post_init__(self) -> None:
        if not _plain_int(self.rows):
            raise SpecError("a block's rows is a whole number")
        object.__setattr__(self, "rows", int(self.rows))
        if not isinstance(self.sha256, str) or not _SHA256.match(self.sha256):
            raise SpecError("a block's sha256 is 64 lower-case hex digits")


@dataclass(frozen=True)
class BlockCheck:
    """Hashes of the fixed 65,536-row blocks an array's extent overlaps,
    from block number `first_block` (section 6.1)."""

    dtype: str
    first_block: int
    blocks: tuple[Block, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "blocks", tuple(self.blocks))
        if self.dtype not in _TYPE_NAMES:
            raise SpecError(f"a check's dtype is one of {', '.join(sorted(_TYPE_NAMES))}, not {self.dtype!r}")
        if not _plain_int(self.first_block) or self.first_block < 0:
            raise SpecError("a check's firstBlock is a whole number from 0")
        object.__setattr__(self, "first_block", int(self.first_block))
        for index, block in enumerate(self.blocks):
            if not isinstance(block, Block):
                raise SpecError("a check's blocks are Blocks")
            last = index == len(self.blocks) - 1
            if not (0 < block.rows <= BLOCK_ROWS) or (not last and block.rows != BLOCK_ROWS):
                raise SpecError(f"block {self.first_block + index} of a check has {block.rows} rows; "
                                f"every block but the last has {BLOCK_ROWS}, the last 1 to {BLOCK_ROWS}")

    @property
    def end_row(self) -> int:
        """The row just after the last row the check covers."""
        if not self.blocks:
            return self.first_block * BLOCK_ROWS
        return (self.first_block + len(self.blocks) - 1) * BLOCK_ROWS + self.blocks[-1].rows

    def identity_json(self) -> dict[str, Any]:
        return {"dtype": self.dtype, "firstBlock": self.first_block,
                "blocks": [[b.rows, b.sha256] for b in self.blocks]}

    def to_json(self) -> dict[str, Any]:
        return {"kind": "blocks", "dtype": self.dtype, "firstBlock": self.first_block,
                "blocks": [{"rows": block.rows, "sha256": block.sha256} for block in self.blocks]}

    @classmethod
    def from_json(cls, obj: Any) -> "BlockCheck":
        _expect_object(obj, "check", {"kind", "dtype", "firstBlock", "blocks"})
        if obj.get("kind") != "blocks":
            raise SpecError(f"a check's kind is 'blocks', not {obj.get('kind')!r}")
        blocks = _required(obj, "blocks", list, "check")
        parsed = []
        for entry in blocks:
            _expect_object(entry, "block", {"rows", "sha256"})
            parsed.append(Block(_required(entry, "rows", int, "block"), _required(entry, "sha256", str, "block")))
        return cls(_required(obj, "dtype", str, "check"), _required(obj, "firstBlock", int, "check"), tuple(parsed))


# A column's types (section 5.3): what level 2 opens an array as.
DATA_TYPES = ("text", "category", "integer", "natural", "double", "boolean", "date", "datetime", "calendarPeriod")

_TYPE_NAMES = {"f2", "f4", "f8", "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "b1", "str"}

# A raw array's type: a plain number, with its byte order ("|" for one byte).
_RAW_DTYPE = re.compile(r"^(?:[<>][fiu][248]|\|[iub]1)$")


# --- JSON helpers -----------------------------------------------------------


def _expect_object(obj: Any, where: str, allowed: set[str]) -> None:
    """`obj` is a JSON object of the fields `allowed`, none of them null (a
    field is given, or left out: section 4.1)."""
    if not isinstance(obj, dict):
        raise SpecError(f"{where} is a JSON object")
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise SpecError(f"{where} has no field {', '.join(repr(name) for name in unknown)}")
    nulls = sorted(name for name, value in obj.items() if value is None)
    if nulls:
        raise SpecError(f"{where}: {', '.join(repr(name) for name in nulls)} is null; null is never a value: leave "
                        "the field out")


def _required(obj: dict[str, Any], name: str, kind: type, where: str) -> Any:
    if name not in obj:
        raise SpecError(f"{where}: missing {name!r}")
    return _typed(obj[name], name, kind, where)


def _optional(obj: dict[str, Any], name: str, kind: type, where: str) -> Any:
    return _typed(obj[name], name, kind, where) if name in obj else None


def _typed(value: Any, name: str, kind: type, where: str) -> Any:
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise SpecError(f"{where}: {name!r} must be a {kind.__name__}")
    if kind is int:
        _safe(value, f"{where}: {name!r}")
    return value


_SAFE = 2**53 - 1  # JSON integers every reader holds exactly (section 4.1)


def _safe(value: int, where: str) -> int:
    if abs(value) > _SAFE:
        raise SpecError(f"{where}: {value} is beyond ±(2^53 − 1), which not every JSON reader holds exactly")
    return value


def _text_ok(text: str, where: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise SpecError(f"{where}: {text!r} is not valid Unicode (it holds a lone surrogate)") from None


def _all_safe(value: Any, where: str) -> None:
    """A JSON form a spec may hold (section 4.1): every integer within
    ±(2^53 − 1), no floats, every string valid Unicode, nothing that is not
    JSON."""
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, int):
        _safe(value, where)
    elif isinstance(value, float):
        raise SpecError(f"{where}: {value!r} is a JSON float; a spec holds none: write it as a whole number or as "
                        "text, such as \"1.5\"")
    elif isinstance(value, str):
        _text_ok(value, where)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise SpecError(f"{where}: a JSON object's keys are text, not {key!r}")
            _text_ok(key, where)
            _all_safe(item, where)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _all_safe(item, where)
    else:
        raise SpecError(f"{where}: {type(value).__name__} is not JSON")


def _rows_from_json(obj: dict[str, Any], where: str) -> tuple[int, int] | None:
    rows = obj.get("rows")
    if rows is None:
        return None
    if not (isinstance(rows, list) and len(rows) == 2 and all(isinstance(v, int) and not isinstance(v, bool) for v in rows)):
        raise SpecError(f"{where}: 'rows' is [start, end]")
    return (rows[0], rows[1])


# --- stat -------------------------------------------------------------------


@dataclass(frozen=True)
class _Stat:
    size: int
    mtime_ns: int
    ctime_ns: int
    inode: int


def _state(path: str, st: "_Stat") -> dict[str, str]:
    """An unchecked file's identity content (section 7.5)."""
    return {"path": path, "sizeBytes": str(st.size), "mtimeNs": str(st.mtime_ns),
            "ctimeNs": str(st.ctime_ns), "inode": str(st.inode)}


def _stat(path: str) -> _Stat:
    st = os.stat(path)
    return _Stat(st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)


# --- specs ------------------------------------------------------------------


class ArraySpec:
    """A level-1 spec: one array from a file. `Hdf5`, `Npy` and `Raw` are its
    kinds; this base holds what they share."""

    kind: str
    file: File
    rows: tuple[int, int] | None
    check: BlockCheck | None

    def _validate_common(self) -> None:
        object.__setattr__(self, "file", as_file(self.file))
        self._validate_time()
        if self.rows is not None:
            rows = tuple(self.rows)
            if len(rows) != 2 or not all(_plain_int(v) for v in rows):
                raise SpecError("rows is (start, end), two whole numbers")
            rows = (int(rows[0]), int(rows[1]))
            if not 0 <= rows[0] <= rows[1]:
                raise SpecError(f"rows {rows} must have 0 <= start <= end")
            object.__setattr__(self, "rows", rows)
        if self.check is not None:
            if not isinstance(self.check, BlockCheck):
                raise SpecError("check is a BlockCheck")
            if self.rows is None:
                raise SpecError("a check needs rows: the extent it covers")
            start, end = self.rows
            if self.check.first_block != start // BLOCK_ROWS:
                raise SpecError(f"the check's firstBlock is {self.check.first_block}, but the extent starts in block "
                                f"{start // BLOCK_ROWS}")
            wanted = (end - 1) // BLOCK_ROWS - start // BLOCK_ROWS + 1 if end > start else 0
            if len(self.check.blocks) != wanted:
                raise SpecError(f"the check lists {len(self.check.blocks)} blocks; the extent {self.rows} overlaps {wanted}")
            if end > start and self.check.end_row != end:
                raise SpecError(f"the check covers rows to {self.check.end_row}, not to the extent's end {end}")

    def _validate_time(self) -> None:
        """`unit` and `origin` (section 7.2): the array's numbers count
        `unit`s from the moment `origin`, so it holds datetimes. Both or
        neither; the origin kept in its one written form."""
        from .ranges import SECONDS, canonical_moment

        unit, origin = getattr(self, "unit", None), getattr(self, "origin", None)
        if unit is None and origin is None:
            return
        if unit is None or origin is None:
            raise SpecError("an array of numbers counting time from a moment gives both unit (such as \"s\") and "
                            "origin (such as \"1970-01-01T00:00:00Z\" for Unix times)")
        if unit not in SECONDS:
            raise SpecError(f"an array's unit is one of {', '.join(SECONDS)}, not {unit!r}")
        object.__setattr__(self, "origin", canonical_moment(origin, "an array's origin"))

    def _time_json(self) -> dict[str, Any]:
        unit = getattr(self, "unit", None)
        return {} if unit is None else {"unit": unit, "origin": self.origin}

    # Kind-specific: the fields that say what is selected, and the reader.
    def _selection_json(self) -> dict[str, Any]:
        raise NotImplementedError

    def _identity_selection(self) -> dict[str, Any]:
        return self._selection_json()

    def _read_selection(self) -> dict[str, Any]:
        """What it selects from its file, as written, with defaults filled
        in (a raw offset and stride, a CSV format): two specs read the same
        values of one file only if these are equal."""
        return self._selection_json()

    def _make_core(self, path: str) -> "_Core":
        raise NotImplementedError

    def _has_extent(self) -> bool:
        return self.rows is not None

    def _extent_json(self) -> dict[str, Any]:
        """The extent as JSON fields: `rows` here, `bytes` for CSV."""
        return {"rows": list(self.rows)} if self.rows is not None else {}

    def _local_path(self) -> str:
        if isinstance(self.file, FilePattern):
            raise SpecError(f"{self.file} is a template's file pattern, filled in when the template is scanned")
        if isinstance(self.file, SelfFile):
            raise SpecError("this spec names the file holding it, which is not known here: load it from that file")
        if isinstance(self.file, Url):
            return str(_fetching.local_copy(self.file, whole=self.check is None))
        if self._confined is not None:
            _check_within(self.file.path, self._confined)
        return self.file.path

    def open(self, dtype: str | None = None, *, nullable: bool = False) -> "ArrayReader | StringReader":
        """A reader of the array: its values as the file holds them, or, with
        `dtype` (one of `DATA_TYPES`), as a column of that type gives them
        (section 7.1, "Column types"). Checks are verified as blocks are
        read."""
        _check_type(dtype, nullable)
        dtype = self._counted_type(dtype)
        core = self._make_core(self._local_path())
        if dtype is not None:
            try:
                core.set_type(dtype, nullable)
            except BaseException:
                core.close()
                raise
        return StringReader(core) if core.strings else ArrayReader(core)

    def _counted_type(self, dtype: str | None) -> str | None:
        """The type an array with a `unit` opens as: always datetime."""
        if getattr(self, "unit", None) is None:
            return dtype
        if dtype not in (None, "datetime"):
            raise SpecError(f"{self.file}: its numbers count {self.unit} from {self.origin}, so it holds datetimes, "
                            f"not {dtype}")
        return "datetime"

    def _core(self) -> "_Core":
        return self._make_core(self._local_path())

    def urls(self) -> "list[Url]":
        """The `url` file it reads, if it reads one (section 5.5)."""
        return [self.file] if isinstance(self.file, Url) else []

    def checked(self) -> "ArraySpec":
        """The same spec with its extent and block checks, from reading the
        file once. A spec already checked is verified against its check, block
        by block, and returned as it is: a changed file raises, rather than
        being checked anew."""
        core = self._core()
        try:
            if self.check is not None:
                for _block in core.iter_read(0, core.length, BLOCK_ROWS):
                    pass
                core.watch()
                return self
            fields = core.make_check()
            core.watch()  # a file changed while it was hashed raises
        finally:
            core.close()
        return replace(self, **fields)

    def to_json(self, *, base: str | os.PathLike[str] | None = None,
                self_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
        """The JSON form: paths relative to `base` where they can be, the file
        `self_path` as self, and only the fields that were set."""
        obj: dict[str, Any] = {"kind": self.kind, "file": file_to_json(self.file, base=base, self_path=self_path)}
        obj.update(self._selection_json())
        obj.update(self._extent_json())
        if self.check is not None:
            obj["check"] = self.check.to_json()
        return obj

    def identity(self, dtype: str | None = None, *, nullable: bool = False) -> str:
        """What the array holds, read as `dtype` (a column type, or None for
        how level 1 gives it), as a SHA-256 hex digest: never its path when
        it is checked, so a copied or moved file keeps it (section 7.5).
        Defaults are filled in, so specs that read the same values from the
        same file get the same identity, and a reader's identity is its
        spec's. An unchecked local file is opened to learn its extent and the
        file state the identity names; a `url` is never downloaded for it."""
        _check_type(dtype, nullable)
        read_as = self._read_as(self._counted_type(dtype), nullable)
        if self.check is not None or isinstance(self.file, Url):
            return self._identity(self._extent_json(), None, read_as)
        # Unchecked: the file as it is now, named by its stat; not opened.
        path = os.path.realpath(self._local_path())
        try:
            st = _stat(path)
        except OSError as error:
            raise _os_error(path, error, "looked at") from error
        return self._identity(self._extent_json(), _state(path, st), read_as)

    def _read_as(self, dtype: str | None, nullable: bool) -> dict[str, Any] | None:
        """How values are read, as far as it changes them: a column type, and
        `nullable` where it changes the type given (integers and booleans
        become float64 with NaN). A binary category is its integer codes."""
        if dtype is None:
            return None
        if dtype == "category":
            dtype = "integer"
        obj: dict[str, Any] = {"dtype": dtype}
        # nullable changes values for these (NaN for integers and booleans,
        # None for an HDF5 empty string); never for double.
        if nullable and dtype in ("integer", "natural", "boolean", "text", "calendarPeriod"):
            obj["nullable"] = True
        return obj

    def _identity(self, extent: dict[str, Any], state: dict[str, str] | None,
                  read_as: dict[str, Any] | None = None) -> str:
        """`extent` as `_extent_json` gives it; `read_as` how a reader parses
        the values, when that is not the spec's alone (a CSV column's type)."""
        if self.check is not None:
            content: dict[str, Any] = {"check": self.check.identity_json()}
        elif isinstance(self.file, Url):
            content = {"sha256": self.file.sha256}
        else:
            assert state is not None
            content = state
        obj = {"kind": self.kind, "selection": self._identity_selection(), "extent": extent, "content": content}
        if read_as is not None:
            obj["readAs"] = read_as
        return digest(obj)


@dataclass(frozen=True)
class Hdf5(ArraySpec):
    """One dataset of an HDF5 file: 1-D, one `column` of a 2-D dataset, or one
    `field` of a compound one. Its data must be stored in the file itself."""

    file: File
    dataset: str
    column: int | None = None
    field: str | None = None
    rows: tuple[int, int] | None = None
    check: BlockCheck | None = None
    unit: str | None = None
    origin: str | None = None
    # The folder of the document it was loaded from with confine= (ss.load):
    # its file must lie within it. Not saved, not compared.
    _confined: str | None = dataclasses.field(default=None, compare=False, repr=False)
    kind = "hdf5"

    def __post_init__(self) -> None:
        self._validate_common()
        if not isinstance(self.dataset, str) or not self.dataset.strip("/"):
            raise SpecError("dataset is the dataset's name")
        # "x", "/x", "//x" and "x/" name one dataset: kept as "/x".
        object.__setattr__(self, "dataset", "/" + "/".join(part for part in self.dataset.split("/") if part))
        if self.column is not None and self.field is not None:
            raise SpecError("an hdf5 array selects a column or a field, not both")
        if self.column is not None and (not _plain_int(self.column) or self.column < 0):
            raise SpecError("column is a whole number from 0")
        if self.field is not None and not isinstance(self.field, str):
            raise SpecError("field is a field's name")
        _all_safe(self.to_json(), "hdf5 array")

    def _selection_json(self) -> dict[str, Any]:
        obj: dict[str, Any] = {"dataset": self.dataset}
        if self.column is not None:
            obj["column"] = int(self.column)
        if self.field is not None:
            obj["field"] = self.field
        return {**obj, **self._time_json()}

    def _make_core(self, path: str) -> "_Core":
        return _Hdf5Core(self, path)


@dataclass(frozen=True)
class Npy(ArraySpec):
    """A 1-D `.npy` file of plain numbers."""

    file: File
    rows: tuple[int, int] | None = None
    check: BlockCheck | None = None
    unit: str | None = None
    origin: str | None = None
    # The folder of the document it was loaded from with confine= (ss.load):
    # its file must lie within it. Not saved, not compared.
    _confined: str | None = dataclasses.field(default=None, compare=False, repr=False)
    kind = "npy"

    def __post_init__(self) -> None:
        self._validate_common()
        _all_safe(self.to_json(), "npy array")

    def _selection_json(self) -> dict[str, Any]:
        return self._time_json()

    def _make_core(self, path: str) -> "_Core":
        return _NpyCore(self, path)


@dataclass(frozen=True)
class Raw(ArraySpec):
    """Values of one plain number type, with its byte order (`"<f4"`, `">i2"`,
    `"|u1"`, `"|b1"`), in a binary file: from `offset` bytes, `stride` bytes
    apart (default: packed)."""

    file: File
    dtype: str
    offset: int | None = None
    stride: int | None = None
    rows: tuple[int, int] | None = None
    check: BlockCheck | None = None
    unit: str | None = None
    origin: str | None = None
    # The folder of the document it was loaded from with confine= (ss.load):
    # its file must lie within it. Not saved, not compared.
    _confined: str | None = dataclasses.field(default=None, compare=False, repr=False)
    kind = "raw"

    def __post_init__(self) -> None:
        self._validate_common()
        if not isinstance(self.dtype, str) or not _RAW_DTYPE.match(self.dtype):
            raise SpecError(f"a raw array's dtype is a plain number type with its byte order, such as '<f4', "
                            f"'>i2' or '|u1', not {self.dtype!r}")
        itemsize = np.dtype(self.dtype).itemsize
        if self.offset is not None and (not _plain_int(self.offset) or self.offset < 0):
            raise SpecError("offset is a whole number of bytes from 0")
        if self.stride is not None:
            if not _plain_int(self.stride):
                raise SpecError("stride is a whole number of bytes")
            if self.stride < itemsize:
                raise SpecError(f"stride {self.stride} is less than the {itemsize}-byte item size")
        if self.check is not None and self.check.dtype != type_name(np.dtype(self.dtype)):
            raise SpecError(f"a raw array of {self.dtype} cannot have a check made from {self.check.dtype} values")
        _all_safe(self.to_json(), "raw array")

    def _selection_json(self) -> dict[str, Any]:
        obj: dict[str, Any] = {"dtype": self.dtype}
        if self.offset is not None:
            obj["offset"] = int(self.offset)
        if self.stride is not None:
            obj["stride"] = int(self.stride)
        return {**obj, **self._time_json()}

    def _identity_selection(self) -> dict[str, Any]:
        # Checked, the hashed values say what is held: byte order and layout
        # are how it is stored, not what it is.
        if self.check is not None:
            return {"dtype": type_name(np.dtype(self.dtype)), **self._time_json()}
        return self._read_selection()

    def _read_selection(self) -> dict[str, Any]:
        itemsize = np.dtype(self.dtype).itemsize
        return {"dtype": self.dtype, "offset": int(self.offset or 0),
                "stride": int(self.stride) if self.stride is not None else itemsize, **self._time_json()}

    def _make_core(self, path: str) -> "_Core":
        return _RawCore(self, path, np.dtype(self.dtype), int(self.offset or 0),
                        int(self.stride) if self.stride is not None else None)


def _check_within(path: str, folder: str) -> None:
    """A confined array's file (section 4.1): within `folder` once links are
    followed, and a regular file (a FIFO would block when opened)."""
    real = os.path.realpath(path)
    if os.path.commonpath([real, folder]) != folder:
        raise SpecError(f"{path} leads to {real}, outside {folder}: the spec was loaded confined to its folder")
    try:
        mode = os.stat(real).st_mode
    except OSError:
        return  # not there: opening it says so
    if not stat.S_ISREG(mode):
        raise SpecError(f"{path} is not a regular file, and the spec was loaded confined to its folder")


CONFINE = (False, True, "checked")


def check_confine(confine: Any) -> None:
    if not any(confine is value or (isinstance(value, str) and confine == value) for value in CONFINE):
        raise SpecError(f"confine is False, True or \"checked\", not {confine!r}")


def selection_key(array: ArraySpec) -> str:
    """What an array reads, apart from its extent and check: its kind, file
    and selection as written, defaults filled in."""
    return json.dumps([array.kind, str(array.file), array._read_selection()], sort_keys=True)


def array_from_json(obj: Any, *, base: str | os.PathLike[str] | None = None,
                    self_path: str | os.PathLike[str] | None = None, confine: bool | str = False) -> ArraySpec:
    """Reads a level-1 spec's JSON form. Relative paths are taken from `base`.
    With `confine` (True, or "checked" for arrays without a check), its
    file must be a relative path within `base`, now and when opened."""
    if not isinstance(obj, dict):
        raise SpecError("an array is a JSON object")
    kind = obj.get("kind")
    if kind not in _KINDS:
        raise SpecError(f"an array's kind is one of {', '.join(_KINDS)}, not {kind!r}")
    fields, make = _KINDS[kind]
    _expect_object(obj, f"{kind} array", {"kind", "file", "check"} | fields)
    check_confine(confine)
    confined = confine is True or (confine == "checked" and obj.get("check") is None)
    if confined and base is None:
        raise SpecError("confine keeps files within the folder of the document read: give base")
    made = make(obj, file_from_json(obj.get("file"), base=base, self_path=self_path, confine=confined))
    return replace(made, _confined=os.path.realpath(os.fspath(base))) if confined else made


def _rows_and_check(obj: dict[str, Any], what: str) -> dict[str, Any]:
    check = BlockCheck.from_json(obj["check"]) if obj.get("check") is not None else None
    return {"rows": _rows_from_json(obj, what), "check": check, **time_from_json(obj, what)}


def time_from_json(obj: dict[str, Any], what: str) -> dict[str, Any]:
    """An array's `unit` and `origin`, when given."""
    return {"unit": _optional(obj, "unit", str, what), "origin": _optional(obj, "origin", str, what)}


# Each kind's own JSON fields (besides kind, file and check), and how its spec
# is made from them. Other modules add kinds (csv).
_KINDS: dict[str, tuple[set[str], Any]] = {
    "hdf5": ({"dataset", "column", "field", "rows", "unit", "origin"},
             lambda obj, file: Hdf5(
                 file, _required(obj, "dataset", str, "hdf5 array"), column=_optional(obj, "column", int, "hdf5 array"),
                 field=_optional(obj, "field", str, "hdf5 array"), **_rows_and_check(obj, "hdf5 array"))),
    "npy": ({"rows", "unit", "origin"}, lambda obj, file: Npy(file, **_rows_and_check(obj, "npy array"))),
    "raw": ({"dtype", "offset", "stride", "rows", "unit", "origin"},
            lambda obj, file: Raw(
                file, _required(obj, "dtype", str, "raw array"), offset=_optional(obj, "offset", int, "raw array"),
                stride=_optional(obj, "stride", int, "raw array"), **_rows_and_check(obj, "raw array"))),
}


# --- readers ----------------------------------------------------------------

# Verified blocks a reader keeps, by size: values given out always come from a
# block read and verified in this open, never from a later re-read the file's
# times might not show changed (section 6.2). At least one block is kept.
_KEPT_BYTES = 32 << 20

# Unchecked reads of spread-out values are read this many bytes at a time.
_CHUNK_BYTES = 16 << 20


def _os_error(path: str, error: BaseException, doing: str) -> Error:
    """An OS or decoding failure as a seriessource error."""
    if isinstance(error, Error):
        return error
    if isinstance(error, (FileNotFoundError, NotADirectoryError)):
        return SourceMissingError(f"{path} is not there")
    if isinstance(error, (PermissionError, IsADirectoryError)):
        return SourceMissingError(f"{path} cannot be read: {error}")
    return SourceChangedError(f"{path} could not be {doing}: {error}")


def _nbytes(values: np.ndarray) -> int:
    if values.dtype == object:
        return sum(len(text) for text in values.tolist() if text is not None) + 50 * len(values)
    return int(values.nbytes)


def _check_type(dtype: str | None, nullable: bool) -> None:
    if dtype is not None and dtype not in DATA_TYPES:
        raise SpecError(f"a column's dtype is one of {', '.join(DATA_TYPES)}, not {dtype!r}")
    if not isinstance(nullable, bool):
        raise SpecError("nullable is true or false")


_NAT = np.iinfo(np.int64).min


class _Core:
    """Reads file rows, verifies blocks and watches the file (section 6)."""

    strings = False
    _as: str | None = None  # the column type values are given as, if any
    _nullable = False
    _out: np.dtype | None = None  # the type given out, once set_type has run
    stored_dtype: np.dtype  # as in the file
    file_rows: int
    may_grow = True  # an array with an extent may see its file grow (HDF5: never)
    _counted = "rows"  # what a block counts: rows, or an Array2D's values

    def __init__(self, spec: ArraySpec, path: str) -> None:
        self.spec = spec
        self.path = path
        self._closed = False
        self._lock = threading.RLock()
        self._kept: OrderedDict[int, np.ndarray] = OrderedDict()
        self._kept_bytes = 0
        try:
            before = _stat(path)
        except OSError as error:
            raise _os_error(path, error, "opened") from error
        try:
            try:
                self._open()
            except (OSError, UnicodeDecodeError) as error:
                raise _os_error(path, error, "opened") from error
            after = _stat(path)
            if after != before:
                raise SourceChangedError(f"{path} changed while it was being opened")
            self._stat = self._opened = after
            self._realpath = os.path.realpath(path)
            self.extent = self._extent()
        except BaseException as error:
            self.close()
            if isinstance(error, OSError) and not isinstance(error, Error):
                raise _os_error(path, error, "opened") from error
            raise

    @property
    def dtype(self) -> np.dtype:
        """The type of the values given out: native byte order; booleans as uint8."""
        if self._out is not None:
            return self._out
        if self.strings:
            return np.dtype(object)
        if self.stored_dtype.kind == "b":
            return np.dtype(np.uint8)
        return self.stored_dtype.newbyteorder("=")

    def _where(self) -> str:
        return self.path

    @property
    def _file_dtype(self) -> np.dtype:
        """The type values are read from the file as, before any column type:
        native byte order, booleans as uint8."""
        stored = self.stored_dtype
        return np.dtype(np.uint8) if stored.kind == "b" else stored.newbyteorder("=")

    # -- column types (section 7.1), for binary files

    def set_type(self, dtype: str, nullable: bool) -> None:
        """Gives values as a column of `dtype`: raises if the file holds a
        type such a column cannot be read from."""
        stored = self.stored_dtype
        kind = "s" if self.strings else stored.kind
        size = 0 if self.strings else stored.itemsize
        floats = kind == "f" and size in (4, 8)
        ints = kind in "iu"
        if dtype == "double":
            ok, out = floats, np.float64
        elif dtype in ("integer", "natural", "category"):
            ok, out = ints or (nullable and floats), (np.float64 if nullable else np.int64)
        elif dtype == "boolean":
            ok, out = kind == "b" or (kind == "u" and size == 1) or (nullable and floats), \
                (np.float64 if nullable else np.uint8)
        elif dtype == "datetime" and getattr(self.spec, "unit", None) is not None:
            ok, out = floats or ints, np.dtype("datetime64[ns]")  # numbers counting units from an origin
        elif dtype == "datetime":
            ok, out = kind == "i" and size == 8, np.dtype("datetime64[ns]")
        elif dtype == "date":
            ok, out = kind == "i" and size == 4, np.dtype("datetime64[D]")
        else:  # text, calendarPeriod
            ok, out = kind == "s", np.dtype(object)
        if not ok:
            held = "strings" if self.strings else f"{stored} values"
            raise SourceChangedError(f"{self._where()} holds {held}, which {'an' if dtype[0] in 'aeiou' else 'a'} {dtype} column cannot be read from "
                                     "(section 7.1, Column types)")
        self._as, self._nullable, self._out = dtype, nullable, np.dtype(out)

    def _typed(self, values: np.ndarray, row: int) -> np.ndarray:
        """Values read from row `row` of the array, as the column type gives
        them, or SourceChangedError naming the first that breaks its rules."""
        dtype, nullable = self._as, self._nullable
        if dtype is None:
            return values

        def bad(mask: np.ndarray, what: str) -> SourceChangedError:
            at = int(np.argmax(mask))
            return SourceChangedError(f"{self._where()}, {self._place(row + at)}: {values[at]!r} is not {what}")

        def no_value(mask: np.ndarray) -> None:
            if not nullable and mask.any():
                at = int(np.argmax(mask))
                raise SourceChangedError(f"{self._where()}, {self._place(row + at)} has no value, and the column is "
                                         "not nullable")

        if dtype in ("text", "calendarPeriod"):
            out = values.copy()
            empty = np.array([text == "" for text in out.tolist()], dtype=bool)
            if nullable:
                out[empty] = None  # in HDF5, an empty string is no value only in a nullable column
            if dtype == "calendarPeriod":
                from .csvarrays import _period_exists
                wrong = np.array([text is not None and not _period_exists(text) for text in out.tolist()], dtype=bool)
                if wrong.any():
                    raise bad(wrong, "a calendar period that exists")
            return out
        if dtype == "double":
            return values.astype(np.float64)
        if dtype in ("integer", "natural", "category"):
            if values.dtype.kind == "f":  # nullable, stored as floats
                missing = np.isnan(values)
                no_value(missing)
                if (~np.isfinite(values) & ~missing).any():
                    raise bad(~np.isfinite(values) & ~missing, "a whole number")
                if (np.floor(values) != values)[~missing].any():
                    raise bad((np.floor(values) != values) & ~missing, "a whole number")
            if values.size and values.dtype.kind in "iuf":
                if dtype == "natural" and (values < 0).any():
                    raise bad(values < 0, "a whole number from 0")
                if self._out == np.float64 and values.dtype.kind in "iu" and values.dtype.itemsize == 8:
                    big = (values > 2**53) if values.dtype.kind == "u" else ((values > 2**53) | (values < -2**53))
                    if big.any():
                        raise bad(big, "a whole number a nullable column holds exactly")
                if self._out == np.int64 and values.dtype == np.uint64 and (values > np.iinfo(np.int64).max).any():
                    raise bad(values > np.iinfo(np.int64).max, "a whole number that fits in 64 signed bits")
            return values.astype(self._out)
        if dtype == "boolean":
            if values.dtype.kind == "f":
                missing = np.isnan(values)
                no_value(missing)
                if ((values != 0) & (values != 1) & ~missing).any():
                    raise bad((values != 0) & (values != 1) & ~missing, "0 or 1")
            elif (values > 1).any():
                raise bad(values > 1, "0 or 1")
            return values.astype(self._out)
        if dtype == "datetime" and getattr(self.spec, "unit", None) is not None:
            from .ranges import counted_moments

            return counted_moments(values, self.spec.unit, self.spec.origin, nullable, self._where(), row)
        if dtype == "datetime":
            no_value(values == _NAT)
            return values.astype(np.int64).view("datetime64[ns]")
        if dtype == "date":
            days = values.astype(np.int64)
            missing = values == np.iinfo(np.int32).min
            no_value(missing)
            days[missing] = _NAT
            return days.view("datetime64[D]")
        raise AssertionError(dtype)

    def _place(self, index: int) -> str:
        """Where value `index` of the array is, for an error."""
        return f"row {index}"

    # Kind-specific; the defaults are for binary files, addressed by row.
    def _extent(self) -> tuple[int, int]:
        """The file rows the spec reads, checked against the file."""
        spec = self.spec
        extent = spec.rows if spec.rows is not None else (0, self.file_rows)
        if extent[1] > self.file_rows:
            raise SourceChangedError(f"{self._where()} holds {self.file_rows} rows, not the {extent[1]} the spec reads")
        if spec.check is not None and type_name(self.stored_dtype) != spec.check.dtype:
            raise SourceChangedError(f"{self._where()} holds {type_name(self.stored_dtype)} values, not the "
                                     f"{spec.check.dtype} its check was made from")
        return extent

    def _extent_json(self) -> dict[str, Any]:
        return {"rows": list(self.extent)}

    def _read_as(self) -> dict[str, Any] | None:
        """How this reader reads values, as `ArraySpec._read_as` gives it."""
        return self.spec._read_as(self._as, self._nullable)

    def make_check(self) -> dict[str, Any]:
        """The spec fields `checked()` sets: the extent and its check."""
        start, end = self.extent
        first = start // BLOCK_ROWS
        blocks = []
        if end > start:
            for number in range(first, (end - 1) // BLOCK_ROWS + 1):
                block_start = number * BLOCK_ROWS
                # The last block ends with the extent, so the same rows
                # always give the same check, whatever follows them.
                values = self.read_exact(block_start, min(block_start + BLOCK_ROWS, end))
                blocks.append(Block(len(values), hash_values(values)))
        return {"rows": (start, end), "check": BlockCheck(type_name(self.stored_dtype), first, tuple(blocks))}

    def _fetch_verified(self, number: int) -> np.ndarray:
        """Block `number` as given out, read whole and verified against the
        check, or SourceChangedError."""
        check = self.spec.check
        block = check.blocks[number - check.first_block]
        block_start = number * BLOCK_ROWS
        where = f"block {number} of {self._where()} ({self._counted} {block_start} to {block_start + block.rows})"
        try:
            values = self.read_exact(block_start, block_start + block.rows)
        except SourceChangedError as error:
            raise SourceChangedError(f"{where} is no longer all there: {error}") from None
        if hash_values(values) != block.sha256:
            raise SourceChangedError(f"{where} is not what its check says")
        return values

    def _open(self) -> None:
        raise NotImplementedError

    def _read_file(self, start: int, end: int) -> np.ndarray:
        """Rows from the file, as given out (native order; booleans as their
        bytes); may be short if the file is."""
        raise NotImplementedError

    def _holds(self, end: int) -> bool:
        raise NotImplementedError

    def _close(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._kept.clear()
            self._kept_bytes = 0
            self._close()

    @property
    def length(self) -> int:
        return self.extent[1] - self.extent[0]

    def identity(self, read_as: Any = "reader") -> str:
        """The identity of what this reader reads: for an unchecked local
        file, of the file as it was opened (section 7.5)."""
        if read_as == "reader":
            read_as = self._read_as()
        with self._lock:
            self._check_open()
            self.watch()
            spec = self.spec
            if spec.check is not None or isinstance(spec.file, Url):
                return spec._identity(spec._extent_json(), None, read_as)
            # As the spec's own: its extent as given, the file as it was opened.
            return spec._identity(spec._extent_json(), _state(self._realpath, self._opened), read_as)

    def _check_open(self) -> None:
        if self._closed:
            raise Error(f"the reader of {self._where()} is closed")

    def read_exact(self, start: int, end: int) -> np.ndarray:
        """File rows `start` to `end`, as given out, or SourceChangedError."""
        try:
            values = self._read_file(start, end)
        except (OSError, UnicodeDecodeError) as error:
            raise _os_error(self.path, error, "read") from error
        if len(values) != end - start:
            raise SourceChangedError(f"{self._where()} gave {len(values)} of rows {start} to {end}: it has changed")
        if self.stored_dtype.kind == "b" and values.size and values.max() > 1:
            raise SourceChangedError(f"{self._where()} holds a boolean that is neither 0 nor 1")
        return values

    def watch(self) -> None:
        try:
            now = _stat(self.path)
        except OSError as error:
            raise SourceChangedError(f"{self.path} cannot be looked at any more: {error}") from error
        if now == self._stat:
            return
        if not self.spec._has_extent() or not self.may_grow:
            raise SourceChangedError(f"{self.path} changed after it was opened")
        if now.inode != self._stat.inode:
            raise SourceChangedError(f"{self.path} was replaced after it was opened")
        try:
            holds = self._holds(self.extent[1])
        except (OSError, UnicodeDecodeError) as error:
            raise _os_error(self.path, error, "read") from error
        if not holds:
            raise SourceChangedError(f"{self._where()} no longer holds the {self.extent[1]} rows the spec reads")
        self._stat = now

    def _block(self, number: int) -> np.ndarray:
        """Block `number`, read whole and verified, kept for later reads."""
        kept = self._kept.get(number)
        if kept is not None:
            self._kept.move_to_end(number)
            return kept
        try:
            values = self._fetch_verified(number)
        except SourceChangedError as error:
            # Which block, for whoever tells the user what to do about it.
            if getattr(error, "block", None) is None:
                error.block = number
            raise
        values.flags.writeable = False
        self._kept[number] = values
        self._kept_bytes += _nbytes(values)
        while self._kept_bytes > _KEPT_BYTES and len(self._kept) > 1:
            _, dropped = self._kept.popitem(last=False)
            self._kept_bytes -= _nbytes(dropped)
        return values

    def read(self, start: int, end: int) -> np.ndarray:
        if not (_plain_int(start) and _plain_int(end) and 0 <= start <= end <= self.length):
            raise IndexError(f"rows {start} to {end} are not within the array's {self.length}")
        with self._lock:
            self._check_open()
            self.watch()
            first = self.extent[0] + int(start)
            last = self.extent[0] + int(end)
            if self.spec.check is None:
                values = self.read_exact(first, last)
                self.watch()  # a file changed while it was read raises
                return self._typed(values, int(start))
            if last == first:
                return np.empty(0, dtype=self.dtype)
            pieces = []
            for number in range(first // BLOCK_ROWS, (last - 1) // BLOCK_ROWS + 1):
                block_start = number * BLOCK_ROWS
                values = self._block(number)
                pieces.append(values[max(first, block_start) - block_start:min(last, block_start + len(values)) - block_start])
            values = pieces[0].copy() if len(pieces) == 1 else np.concatenate(pieces)
            return self._typed(values, int(start))

    def iter_read(self, start: int, end: int, size: int) -> Iterator[np.ndarray]:
        if not _plain_int(size) or size < 1:
            raise ValueError(f"block_size is a whole number from 1, not {size!r}")
        for offset in range(start, end, size):
            yield self.read(offset, min(offset + size, end))


def _pread_into(handle: Any, buffer: bytearray | memoryview, offset: int) -> int:
    """Fills `buffer` from `offset`; the number of bytes read (short at the
    end of the file)."""
    view = memoryview(buffer)
    done = 0
    while done < len(view):
        if hasattr(os, "preadv"):
            got = os.preadv(handle.fileno(), [view[done:]], offset + done)
        else:
            handle.seek(offset + done)
            got = handle.readinto(view[done:])
        if not got:
            break
        done += got
    return done


def raw_rows(size: int, offset: int, itemsize: int, stride: int) -> int:
    """The whole rows a raw file of `size` bytes holds."""
    usable = size - offset - itemsize
    return 0 if usable < 0 else usable // stride + 1


class _RawCore(_Core):
    def __init__(self, spec: ArraySpec, path: str, dtype: np.dtype, offset: int, stride: int | None) -> None:
        self.stored_dtype = dtype
        self._offset = offset
        self._stride_given = stride
        super().__init__(spec, path)

    @property
    def _stride(self) -> int:
        return self._stride_given if self._stride_given is not None else self.stored_dtype.itemsize

    def _count(self, size: int) -> int:
        return raw_rows(size, self._offset, self.stored_dtype.itemsize, self._stride)

    def _open(self) -> None:
        self._handle = open(self.path, "rb")
        self.file_rows = self._count(os.fstat(self._handle.fileno()).st_size)

    def _holds(self, end: int) -> bool:
        return self._count(os.fstat(self._handle.fileno()).st_size) >= end

    def _read_file(self, start: int, end: int) -> np.ndarray:
        """Packed values are read straight into the result; spread-out ones
        a chunk at a time, so memory stays near the result's size."""
        count = max(end - start, 0)
        stored = self.stored_dtype
        itemsize = stored.itemsize
        if self._stride == itemsize:
            buffer = bytearray(count * itemsize)
            got = _pread_into(self._handle, buffer, self._offset + start * itemsize)
            values = np.frombuffer(buffer, dtype=stored, count=got // itemsize)
        else:
            values = np.empty(count, dtype=stored)
            per_chunk = max(1, _CHUNK_BYTES // self._stride)
            filled = 0
            while filled < count:
                rows = min(per_chunk, count - filled)
                buffer = bytearray((rows - 1) * self._stride + itemsize)
                got = _pread_into(self._handle, buffer, self._offset + (start + filled) * self._stride)
                available = 0 if got < itemsize else min(rows, (got - itemsize) // self._stride + 1)
                values[filled:filled + available] = np.ndarray(
                    (available,), dtype=stored, buffer=buffer, strides=(self._stride,))
                filled += available
                if available < rows:
                    break
            values = values[:filled]
        if stored.kind == "b":
            return values.view(np.uint8)
        if not stored.isnative:
            values = values.byteswap(inplace=True).view(stored.newbyteorder("="))
        return values

    def _close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle is not None:
            handle.close()


def npy_header(handle: Any) -> tuple[tuple[int, ...], bool, np.dtype]:
    """(shape, fortran order, dtype) of the `.npy` file open in `handle`,
    which is left at its first value; ValueError if it is not one."""
    fmt = np.lib.format
    version = fmt.read_magic(handle)
    if version == (1, 0):
        return fmt.read_array_header_1_0(handle)
    if version == (2, 0):
        return fmt.read_array_header_2_0(handle)
    read = getattr(fmt, "_read_array_header", None)
    if read is None:  # numpy 2 keeps it in its implementation module
        from numpy.lib import _format_impl

        read = _format_impl._read_array_header
    return read(handle, version)


class _NpyCore(_RawCore):
    """A `.npy` file: a raw packed array whose type, offset and length its
    header gives."""

    def __init__(self, spec: ArraySpec, path: str) -> None:
        super().__init__(spec, path, np.dtype("u1"), 0, None)  # until the header is read

    def _header(self) -> tuple[int, np.dtype, int]:
        """(rows, dtype, data offset), read from the open handle."""
        self._handle.seek(0)
        try:
            shape, fortran, dtype = npy_header(self._handle)
        except (ValueError, SyntaxError) as error:
            raise SourceChangedError(f"{self.path} is not a .npy file: {error}") from error
        if len(shape) != 1:
            raise SourceChangedError(f"{self.path} holds a {len(shape)}-D array; a .npy array is 1-D")
        if dtype.hasobject or dtype.fields is not None or dtype.kind not in "fiub":
            raise SourceChangedError(f"{self.path} holds {dtype} values; a .npy array holds plain numbers")
        return int(shape[0]), dtype, self._handle.tell()

    def _open(self) -> None:
        self._handle = open(self.path, "rb")
        rows, self.stored_dtype, self._offset = self._header()
        if self._count(os.fstat(self._handle.fileno()).st_size) < rows:
            raise SourceChangedError(f"{self.path} is shorter than its header's {rows} values")
        self.file_rows = rows

    def _holds(self, end: int) -> bool:
        rows, dtype, offset = self._header()
        if dtype != self.stored_dtype or offset != self._offset:
            raise SourceChangedError(f"{self.path}'s header changed after it was opened")
        return rows >= end and super()._holds(end)


def _h5py() -> Any:
    try:
        import h5py
    except ImportError as error:
        raise Error("reading HDF5 needs h5py: pip install 'seriessource[hdf5]'") from error
    return h5py


class _Hdf5Core(_Core):
    # h5py keeps a file's metadata as it was when opened, so a growing HDF5
    # file is not seen to grow (section 17): any change raises.
    may_grow = False

    def _where(self) -> str:
        spec = self.spec
        selection = f"[:, {spec.column}]" if spec.column is not None else f"[{spec.field!r}]" if spec.field is not None else ""
        return f"{self.path}:{spec.dataset}{selection}"

    def _open(self) -> None:
        h5py = _h5py()
        spec = self.spec
        with open(self.path, "rb"):  # a plain error for a folder or a file that cannot be read
            pass
        try:
            self._file = h5py.File(self.path, "r")
        except OSError as error:
            raise SourceChangedError(f"{self.path} is not an HDF5 file: {error}") from error
        try:
            dataset = self._file.get(spec.dataset)
        except (KeyError, OSError) as error:  # a link that leads nowhere
            raise SourceChangedError(f"{self.path}:{spec.dataset} cannot be reached: {error}") from error
        if not isinstance(dataset, h5py.Dataset):
            raise SourceChangedError(f"{self.path} has no dataset {spec.dataset}")
        # Reached through an external link anywhere on its path, the dataset
        # is in another file, which is not watched.
        if dataset.file.id != self._file.id:
            raise SourceChangedError(f"{self.path}:{spec.dataset} is in another file, {dataset.file.filename}, "
                                     "which is not watched")
        if dataset.external or dataset.is_virtual:
            raise SourceChangedError(f"{self.path}:{spec.dataset} keeps its data in other files, which are not watched")
        dtype = dataset.dtype
        if spec.field is not None:
            if dtype.fields is None or spec.field not in dtype.fields:
                raise SourceChangedError(f"{self.path}:{spec.dataset} has no field {spec.field!r}")
            dtype = dtype.fields[spec.field][0]
        if h5py.check_enum_dtype(dtype) is not None:
            raise SourceChangedError(f"{self._where()} is an enum, which is not read yet (section 7.1): store it as "
                                     "plain integers and give the column categories={...}")
        if spec.column is not None:
            if dataset.ndim != 2:
                raise SourceChangedError(f"{self.path}:{spec.dataset} is {dataset.ndim}-D; a column is of a 2-D dataset")
            if spec.column >= dataset.shape[1]:
                raise SourceChangedError(f"{self.path}:{spec.dataset} has {dataset.shape[1]} columns; no column {spec.column}")
        elif dataset.ndim != 1:
            raise SourceChangedError(f"{self.path}:{spec.dataset} is {dataset.ndim}-D; name a column")
        string = h5py.check_string_dtype(dtype)
        self.strings = string is not None
        self._fixed_length = string is not None and string.length is not None
        self._encoding = string.encoding if string is not None else "utf-8"
        if not self.strings and (dtype.fields is not None or dtype.kind not in "fiub"):
            raise SourceChangedError(f"{self._where()} holds {dtype} values, not numbers or strings")
        self.stored_dtype = dtype
        self._dataset = dataset
        self.file_rows = int(dataset.shape[0])

    def _holds(self, end: int) -> bool:
        return int(self._dataset.shape[0]) >= end

    def _read_file(self, start: int, end: int) -> np.ndarray:
        end = min(end, int(self._dataset.shape[0]))
        if end <= start:
            return np.empty(0, dtype=object if self.strings else self._file_dtype)
        spec = self.spec
        if spec.field is not None:
            values = np.asarray(self._dataset.fields(spec.field)[start:end])
        elif spec.column is not None:
            values = np.asarray(self._dataset[start:end, spec.column])
        else:
            values = np.asarray(self._dataset[start:end])
        if not self.strings:
            if values.dtype.kind == "b":
                return np.ascontiguousarray(values).view(np.uint8)
            return values.astype(self._file_dtype, copy=False)
        texts = []
        for value in values.tolist():
            if isinstance(value, bytes):
                if self._fixed_length:
                    value = value.rstrip(b"\x00")
                value = value.decode(self._encoding)
            texts.append(value)
        return np.asarray(texts, dtype=object)

    def _close(self) -> None:
        handle = getattr(self, "_file", None)
        if handle is not None:
            handle.close()


@runtime_checkable
class IdentifiedArray(Protocol):
    """An array that can say what it holds (section 7.5)."""

    def identity(self) -> str: ...


class _Reader:
    def __init__(self, core: _Core) -> None:
        self._core = core

    @property
    def length(self) -> int:
        return self._core.length

    def iter_blocks(self, block_size: int) -> Iterator[np.ndarray]:
        return self._core.iter_read(0, self.length, block_size)

    def identity(self) -> str:
        """What this reader reads: an unchecked file as it was when opened."""
        return self._core.identity()

    def close(self) -> None:
        self._core.close()

    def __enter__(self) -> Any:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class ArrayReader(_Reader):
    """An `ArraySource` over a level-1 spec's numbers: native byte order,
    booleans as uint8 0 and 1."""

    @property
    def dtype(self) -> np.dtype:
        return self._core.dtype

    def read_range(self, start: int, end: int) -> np.ndarray:
        return self._core.read(start, end)


class StringReader(_Reader):
    """A `StringSource` over a level-1 spec's strings."""

    def read_strings(self, start: int, end: int) -> np.ndarray:
        return self._core.read(start, end)
