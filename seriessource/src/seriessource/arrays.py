"""Level 1: how to pull one 1-D array out of a file (doc/seriessource.md, sections 5 and 6).

Kinds built so far: `Hdf5`, `Npy` and `Raw`. Each is a value: made once,
never changed. `open()` gives a reader (an `ArraySource`, or a
`StringSource` for strings); `checked()` gives the same spec with block
checks and an extent; `to_json()` and `array_from_json()` are its one JSON
form; `identity()` names what it holds.
"""

from __future__ import annotations

import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, Iterator, Protocol, runtime_checkable

import numpy as np

from . import fetching as _fetching
from .canonical import digest
from .errors import Error, SourceChangedError, SourceMissingError, SpecError
from .files import File, Path, SelfFile, Url, as_file, file_from_json, file_to_json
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


_TYPE_NAMES = {"f2", "f4", "f8", "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "b1", "str"}

# A raw array's type: a plain number, with its byte order ("|" for one byte).
_RAW_DTYPE = re.compile(r"^(?:[<>][fiu](?:2|4|8)|[<>]f2|\|[iub]1)$")


# --- JSON helpers -----------------------------------------------------------


def _expect_object(obj: Any, where: str, allowed: set[str]) -> None:
    if not isinstance(obj, dict):
        raise SpecError(f"{where} is a JSON object")
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise SpecError(f"{where} has no field {', '.join(repr(name) for name in unknown)}")


def _required(obj: dict[str, Any], name: str, kind: type, where: str) -> Any:
    value = obj.get(name)
    if value is None:
        raise SpecError(f"{where}: missing {name!r}")
    return _typed(value, name, kind, where)


def _optional(obj: dict[str, Any], name: str, kind: type, where: str) -> Any:
    value = obj.get(name)
    return None if value is None else _typed(value, name, kind, where)


def _typed(value: Any, name: str, kind: type, where: str) -> Any:
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise SpecError(f"{where}: {name!r} must be a {kind.__name__}")
    return value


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


def _stat(path: str) -> _Stat:
    st = os.stat(path)
    return _Stat(st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)


# --- specs ------------------------------------------------------------------


class _ArraySpec:
    """What every level-1 kind shares."""

    kind: str
    file: File
    rows: tuple[int, int] | None
    check: BlockCheck | None

    def _validate_common(self) -> None:
        object.__setattr__(self, "file", as_file(self.file))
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
            if end > start and self.check.end_row < end:
                raise SpecError(f"the check covers rows to {self.check.end_row}, short of the extent's end {end}")

    # Kind-specific: the fields that say what is selected, and the reader.
    def _selection_json(self) -> dict[str, Any]:
        raise NotImplementedError

    def _identity_selection(self) -> dict[str, Any]:
        return self._selection_json()

    def _make_core(self, path: str) -> "_Core":
        raise NotImplementedError

    def _local_path(self) -> str:
        if isinstance(self.file, SelfFile):
            raise SpecError("this spec names the file holding it, which is not known here: load it from that file")
        if isinstance(self.file, Url):
            return str(_fetching.local_copy(self.file))
        return self.file.path

    def open(self) -> "ArrayReader | StringReader":
        """A reader of the array. Checks are verified as blocks are read."""
        core = self._make_core(self._local_path())
        return StringReader(core) if core.strings else ArrayReader(core)

    def checked(self) -> "_ArraySpec":
        """The same spec with its extent and block checks, from reading the
        file once. A spec already checked is verified against its check, block
        by block, and returned as it is: a changed file raises, rather than
        being checked anew."""
        core = self._make_core(self._local_path())
        try:
            if self.check is not None:
                for _block in core.iter_read(0, core.length, BLOCK_ROWS):
                    pass
                core.watch()
                return self
            start, end = core.extent
            first = start // BLOCK_ROWS
            blocks = []
            if end > start:
                for number in range(first, (end - 1) // BLOCK_ROWS + 1):
                    block_start = number * BLOCK_ROWS
                    block_end = min(block_start + BLOCK_ROWS, core.file_rows)
                    values = core.read_exact(block_start, block_end)
                    blocks.append(Block(len(values), hash_values(values)))
            core.watch()  # a file changed while it was hashed raises
            check = BlockCheck(type_name(core.stored_dtype), first, tuple(blocks))
        finally:
            core.close()
        return replace(self, rows=(start, end), check=check)

    def to_json(self, *, base: str | os.PathLike[str] | None = None,
                self_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
        """The JSON form: paths relative to `base` where they can be, the file
        `self_path` as self, and only the fields that were set."""
        obj: dict[str, Any] = {"kind": self.kind, "file": file_to_json(self.file, base=base, self_path=self_path)}
        obj.update(self._selection_json())
        if self.rows is not None:
            obj["rows"] = list(self.rows)
        if self.check is not None:
            obj["check"] = self.check.to_json()
        return obj

    def identity(self) -> str:
        """What the array holds, as a SHA-256 hex digest: never its path when
        it is checked, so a copied or moved file keeps it (section 7.5)."""
        if self.check is not None:
            content: dict[str, Any] = {"check": {"dtype": self.check.dtype, "firstBlock": self.check.first_block,
                                                 "blocks": [[b.rows, b.sha256] for b in self.check.blocks]}}
        elif isinstance(self.file, Url):
            content = {"sha256": self.file.sha256}
        else:
            path = os.path.realpath(self._local_path())
            st = _stat(path)
            content = {"path": path, "sizeBytes": str(st.size), "mtimeNs": str(st.mtime_ns),
                       "ctimeNs": str(st.ctime_ns), "inode": str(st.inode)}
        return digest({"kind": self.kind, "selection": self._identity_selection(),
                       "rows": list(self.rows) if self.rows is not None else None, "content": content})


@dataclass(frozen=True)
class Hdf5(_ArraySpec):
    """One dataset of an HDF5 file: 1-D, one `column` of a 2-D dataset, or one
    `field` of a compound one. Its data must be stored in the file itself."""

    file: File
    dataset: str
    column: int | None = None
    field: str | None = None
    rows: tuple[int, int] | None = None
    check: BlockCheck | None = None
    kind = "hdf5"

    def __post_init__(self) -> None:
        self._validate_common()
        if not isinstance(self.dataset, str) or not self.dataset:
            raise SpecError("dataset is the dataset's name")
        if self.column is not None and self.field is not None:
            raise SpecError("an hdf5 array selects a column or a field, not both")
        if self.column is not None and (not _plain_int(self.column) or self.column < 0):
            raise SpecError("column is a whole number from 0")
        if self.field is not None and not isinstance(self.field, str):
            raise SpecError("field is a field's name")

    def _selection_json(self) -> dict[str, Any]:
        obj: dict[str, Any] = {"dataset": self.dataset}
        if self.column is not None:
            obj["column"] = int(self.column)
        if self.field is not None:
            obj["field"] = self.field
        return obj

    def _make_core(self, path: str) -> "_Core":
        return _Hdf5Core(self, path)


@dataclass(frozen=True)
class Npy(_ArraySpec):
    """A 1-D `.npy` file of plain numbers."""

    file: File
    rows: tuple[int, int] | None = None
    check: BlockCheck | None = None
    kind = "npy"

    def __post_init__(self) -> None:
        self._validate_common()

    def _selection_json(self) -> dict[str, Any]:
        return {}

    def _make_core(self, path: str) -> "_Core":
        return _NpyCore(self, path)


@dataclass(frozen=True)
class Raw(_ArraySpec):
    """Values of one plain number type, with its byte order (`"<f4"`, `">i2"`,
    `"|u1"`, `"|b1"`), in a binary file: from `offset` bytes, `stride` bytes
    apart (default: packed)."""

    file: File
    dtype: str
    offset: int | None = None
    stride: int | None = None
    rows: tuple[int, int] | None = None
    check: BlockCheck | None = None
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

    def _selection_json(self) -> dict[str, Any]:
        obj: dict[str, Any] = {"dtype": self.dtype}
        if self.offset is not None:
            obj["offset"] = int(self.offset)
        if self.stride is not None:
            obj["stride"] = int(self.stride)
        return obj

    def _identity_selection(self) -> dict[str, Any]:
        # Checked, the hashed values say what is held: byte order and layout
        # are how it is stored, not what it is.
        if self.check is not None:
            return {"dtype": type_name(np.dtype(self.dtype))}
        return self._selection_json()

    def _make_core(self, path: str) -> "_Core":
        return _RawCore(self, path, np.dtype(self.dtype), int(self.offset or 0),
                        int(self.stride) if self.stride is not None else None)


def array_from_json(obj: Any, *, base: str | os.PathLike[str] | None = None,
                    self_path: str | os.PathLike[str] | None = None) -> _ArraySpec:
    """Reads a level-1 spec's JSON form. Relative paths are taken from `base`."""
    if not isinstance(obj, dict):
        raise SpecError("an array is a JSON object")
    kind = obj.get("kind")
    common = {"kind", "file", "rows", "check"}
    if kind == "hdf5":
        _expect_object(obj, "hdf5 array", common | {"dataset", "column", "field"})
    elif kind == "npy":
        _expect_object(obj, "npy array", common)
    elif kind == "raw":
        _expect_object(obj, "raw array", common | {"dtype", "offset", "stride"})
    else:
        raise SpecError(f"an array's kind is hdf5, npy or raw, not {kind!r}")
    file = file_from_json(obj.get("file"), base=base, self_path=self_path)
    rows = _rows_from_json(obj, f"{kind} array")
    check = BlockCheck.from_json(obj["check"]) if obj.get("check") is not None else None
    if kind == "hdf5":
        return Hdf5(file, _required(obj, "dataset", str, "hdf5 array"), column=_optional(obj, "column", int, "hdf5 array"),
                    field=_optional(obj, "field", str, "hdf5 array"), rows=rows, check=check)
    if kind == "npy":
        return Npy(file, rows=rows, check=check)
    return Raw(file, _required(obj, "dtype", str, "raw array"), offset=_optional(obj, "offset", int, "raw array"),
               stride=_optional(obj, "stride", int, "raw array"), rows=rows, check=check)


# --- readers ----------------------------------------------------------------

# Verified blocks kept in memory per reader: values given out always come
# from a block read and verified in this open, never from a later re-read the
# file's times might not show changed (section 6.2).
_KEPT_BLOCKS = 8


class _Core:
    """Reads file rows, verifies blocks and watches the file (section 6)."""

    strings = False
    stored_dtype: np.dtype  # as in the file
    file_rows: int
    may_grow = True  # an array with an extent may see its file grow (HDF5: never)

    def __init__(self, spec: _ArraySpec, path: str) -> None:
        self.spec = spec
        self.path = path
        try:
            before = _stat(path)
        except FileNotFoundError as error:
            raise SourceMissingError(f"{path} is not there") from error
        self._lock = threading.Lock()
        self._kept: OrderedDict[int, np.ndarray] = OrderedDict()
        try:
            self._open()
            after = _stat(path)
            if after != before:
                raise SourceChangedError(f"{path} changed while it was being opened")
            self._stat = after
            self.extent = spec.rows if spec.rows is not None else (0, self.file_rows)
            if self.extent[1] > self.file_rows:
                raise SourceChangedError(f"{self._where()} holds {self.file_rows} rows, not the {self.extent[1]} the spec reads")
            if spec.check is not None and type_name(self.stored_dtype) != spec.check.dtype:
                raise SourceChangedError(f"{self._where()} holds {type_name(self.stored_dtype)} values, not the "
                                         f"{spec.check.dtype} its check was made from")
        except BaseException:
            self.close()
            raise

    @property
    def dtype(self) -> np.dtype:
        """The type of the values given out: native byte order; booleans as uint8."""
        if self.strings:
            return np.dtype(object)
        if self.stored_dtype.kind == "b":
            return np.dtype(np.uint8)
        return self.stored_dtype.newbyteorder("=")

    def _where(self) -> str:
        return self.path

    # Kind-specific.
    def _open(self) -> None:
        raise NotImplementedError

    def _read_file(self, start: int, end: int) -> np.ndarray:
        """Rows from the file as stored; may be short if the file is."""
        raise NotImplementedError

    def _holds(self, end: int) -> bool:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    @property
    def length(self) -> int:
        return self.extent[1] - self.extent[0]

    def read_exact(self, start: int, end: int) -> np.ndarray:
        """File rows `start` to `end`, as given out, or SourceChangedError."""
        values = self._read_file(start, end)
        if len(values) != end - start:
            raise SourceChangedError(f"{self._where()} gave {len(values)} of rows {start} to {end}: it has changed")
        if self.strings:
            return values
        if self.stored_dtype.kind == "b":
            values = np.ascontiguousarray(values).view(np.uint8)
            if values.size and values.max() > 1:
                raise SourceChangedError(f"{self._where()} holds a boolean that is neither 0 nor 1")
            return values
        return values.astype(self.dtype, copy=False)

    def watch(self) -> None:
        try:
            now = _stat(self.path)
        except FileNotFoundError as error:
            raise SourceChangedError(f"{self.path} is gone") from error
        if now == self._stat:
            return
        if self.spec.rows is None or not self.may_grow:
            raise SourceChangedError(f"{self.path} changed after it was opened")
        if now.inode != self._stat.inode:
            raise SourceChangedError(f"{self.path} was replaced after it was opened")
        if not self._holds(self.extent[1]):
            raise SourceChangedError(f"{self._where()} no longer holds the {self.extent[1]} rows the spec reads")
        self._stat = now

    def _block(self, number: int) -> np.ndarray:
        """Block `number`, read whole and verified, kept for later reads."""
        kept = self._kept.get(number)
        if kept is not None:
            self._kept.move_to_end(number)
            return kept
        check = self.spec.check
        assert check is not None
        block = check.blocks[number - check.first_block]
        block_start = number * BLOCK_ROWS
        try:
            values = self.read_exact(block_start, block_start + block.rows)
        except SourceChangedError:
            raise SourceChangedError(f"block {number} of {self._where()} (rows {block_start} to "
                                     f"{block_start + block.rows}) is no longer all there") from None
        if hash_values(values) != block.sha256:
            raise SourceChangedError(f"block {number} of {self._where()} (rows {block_start} to "
                                     f"{block_start + block.rows}) is not what its check says")
        self._kept[number] = values
        if len(self._kept) > _KEPT_BLOCKS:
            self._kept.popitem(last=False)
        return values

    def read(self, start: int, end: int) -> np.ndarray:
        if not (_plain_int(start) and _plain_int(end) and 0 <= start <= end <= self.length):
            raise IndexError(f"rows {start} to {end} are not within the array's {self.length}")
        with self._lock:
            self.watch()
            first = self.extent[0] + int(start)
            last = self.extent[0] + int(end)
            if self.spec.check is None:
                return self.read_exact(first, last)
            if last == first:
                return self.read_exact(first, first)
            pieces = []
            for number in range(first // BLOCK_ROWS, (last - 1) // BLOCK_ROWS + 1):
                block_start = number * BLOCK_ROWS
                values = self._block(number)
                pieces.append(values[max(first, block_start) - block_start:min(last, block_start + len(values)) - block_start])
            return pieces[0].copy() if len(pieces) == 1 else np.concatenate(pieces)

    def iter_read(self, start: int, end: int, size: int) -> Iterator[np.ndarray]:
        if not _plain_int(size) or size < 1:
            raise ValueError(f"block_size is a whole number from 1, not {size!r}")
        for offset in range(start, end, size):
            yield self.read(offset, min(offset + size, end))


def _pread(handle: Any, size: int, offset: int) -> bytes:
    if hasattr(os, "pread"):
        return os.pread(handle.fileno(), size, offset)
    handle.seek(offset)
    return handle.read(size)


class _RawCore(_Core):
    def __init__(self, spec: _ArraySpec, path: str, dtype: np.dtype | None, offset: int, stride: int | None) -> None:
        if dtype is not None:
            self.stored_dtype = dtype
        self._offset = offset
        self._stride_given = stride
        super().__init__(spec, path)

    @property
    def _stride(self) -> int:
        return self._stride_given if self._stride_given is not None else self.stored_dtype.itemsize

    def _count(self, size: int) -> int:
        usable = size - self._offset - self.stored_dtype.itemsize
        return 0 if usable < 0 else usable // self._stride + 1

    def _open(self) -> None:
        self._handle = open(self.path, "rb")
        self.file_rows = self._count(os.fstat(self._handle.fileno()).st_size)

    def _holds(self, end: int) -> bool:
        return self._count(os.fstat(self._handle.fileno()).st_size) >= end

    def _read_file(self, start: int, end: int) -> np.ndarray:
        count = end - start
        if count <= 0:
            return np.empty(0, dtype=self.stored_dtype)
        itemsize = self.stored_dtype.itemsize
        data = _pread(self._handle, (count - 1) * self._stride + itemsize, self._offset + start * self._stride)
        available = 0 if len(data) < itemsize else min(count, (len(data) - itemsize) // self._stride + 1)
        if self._stride == itemsize:
            values = np.frombuffer(data, dtype=self.stored_dtype, count=available)
        else:
            values = np.ndarray((available,), dtype=self.stored_dtype, buffer=data, strides=(self._stride,))
        return values.copy()

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle is not None:
            handle.close()


class _NpyCore(_RawCore):
    def __init__(self, spec: _ArraySpec, path: str) -> None:
        super().__init__(spec, path, None, 0, None)

    def _header(self) -> tuple[int, np.dtype, int]:
        """(rows, dtype, data offset), read from the open handle."""
        fmt = np.lib.format
        self._handle.seek(0)
        try:
            version = fmt.read_magic(self._handle)
            if version == (1, 0):
                shape, fortran, dtype = fmt.read_array_header_1_0(self._handle)
            elif version == (2, 0):
                shape, fortran, dtype = fmt.read_array_header_2_0(self._handle)
            else:
                shape, fortran, dtype = fmt._read_array_header(self._handle, version)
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
        try:
            self._file = h5py.File(self.path, "r")
        except OSError as error:
            raise SourceChangedError(f"{self.path} is not an HDF5 file: {error}") from error
        link = self._file.get(spec.dataset, getlink=True)
        if link is None or not isinstance(self._file.get(spec.dataset), h5py.Dataset):
            raise SourceChangedError(f"{self.path} has no dataset {spec.dataset}")
        if isinstance(link, h5py.ExternalLink):
            raise SourceChangedError(f"{self.path}:{spec.dataset} links to another file, which is not watched")
        dataset = self._file[spec.dataset]
        if dataset.external or dataset.is_virtual:
            raise SourceChangedError(f"{self.path}:{spec.dataset} keeps its data in other files, which are not watched")
        dtype = dataset.dtype
        if spec.field is not None:
            if dtype.fields is None or spec.field not in dtype.fields:
                raise SourceChangedError(f"{self.path}:{spec.dataset} has no field {spec.field!r}")
            dtype = dtype.fields[spec.field][0]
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
            return np.empty(0, dtype=object if self.strings else self.stored_dtype)
        spec = self.spec
        if spec.field is not None:
            values = np.asarray(self._dataset.fields(spec.field)[start:end])
        elif spec.column is not None:
            values = np.asarray(self._dataset[start:end, spec.column])
        else:
            values = np.asarray(self._dataset[start:end])
        if not self.strings:
            return values
        texts = []
        for value in values.tolist():
            if isinstance(value, bytes):
                if self._fixed_length:
                    value = value.rstrip(b"\x00")
                value = value.decode(self._encoding)
            texts.append(value)
        return np.asarray(texts, dtype=object)

    def close(self) -> None:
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
        return self._core.spec.identity()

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
