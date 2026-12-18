"""Level 1: how to pull one 1-D array out of a file (doc/seriessource.md, sections 5 and 6).

Kinds built so far: `Hdf5`, `Npy` and `Raw`. Each is a value: made once,
never changed. `open()` gives a reader (an `ArraySource`, or a
`StringSource` for strings); `checked()` gives the same spec with block
checks and an extent; `to_json()` and `array_from_json()` are its one JSON
form; `identity()` names what it holds.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Any, Iterator, Protocol, runtime_checkable

import numpy as np

from . import downloads as _downloads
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


@dataclass(frozen=True)
class Block:
    rows: int
    sha256: str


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
        if self.first_block < 0:
            raise SpecError("a check's firstBlock cannot be negative")
        for index, block in enumerate(self.blocks):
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
            if len(rows) != 2 or not all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in rows):
                raise SpecError("rows is (start, end)")
            rows = (int(rows[0]), int(rows[1]))
            if not 0 <= rows[0] <= rows[1]:
                raise SpecError(f"rows {rows} must have 0 <= start <= end")
            object.__setattr__(self, "rows", rows)
        if self.check is not None:
            if self.rows is None:
                raise SpecError("a check needs rows: the extent it covers")
            start, end = self.rows
            if self.check.first_block != start // BLOCK_ROWS:
                raise SpecError(f"the check's firstBlock is {self.check.first_block}, but the extent starts in block "
                                f"{start // BLOCK_ROWS}")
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
            return str(_downloads.local_copy(self.file))
        return self.file.path

    def open(self) -> "ArrayReader | StringReader":
        """A reader of the array. Checks are verified as blocks are read."""
        core = self._make_core(self._local_path())
        return StringReader(core) if core.strings else ArrayReader(core)

    def checked(self) -> "_ArraySpec":
        """The same spec with its extent and block checks, from reading the
        file once."""
        core = self._make_core(self._local_path())
        try:
            start, end = core.extent
            first = start // BLOCK_ROWS
            blocks = []
            if end > start:
                for number in range(first, (end - 1) // BLOCK_ROWS + 1):
                    block_start = number * BLOCK_ROWS
                    block_end = min(block_start + BLOCK_ROWS, core.file_rows)
                    values = core.read_file(block_start, block_end)
                    blocks.append(Block(len(values), hash_values(values)))
            check = BlockCheck(type_name(core.dtype), first, tuple(blocks))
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
            path = self._local_path()
            st = _stat(path)
            content = {"path": path, "sizeBytes": str(st.size), "mtimeNs": str(st.mtime_ns),
                       "ctimeNs": str(st.ctime_ns), "inode": str(st.inode)}
        return digest({"kind": self.kind, "selection": self._identity_selection(),
                       "rows": list(self.rows) if self.rows is not None else None, "content": content})


@dataclass(frozen=True)
class Hdf5(_ArraySpec):
    """One dataset of an HDF5 file: 1-D, one `column` of a 2-D dataset, or one
    `field` of a compound one."""

    file: File
    dataset: str
    column: int | None = None
    field: str | None = None
    rows: tuple[int, int] | None = None
    check: BlockCheck | None = None
    kind = "hdf5"

    def __post_init__(self) -> None:
        self._validate_common()
        if self.column is not None and self.field is not None:
            raise SpecError("an hdf5 array selects a column or a field, not both")
        if self.column is not None and (not isinstance(self.column, int) or self.column < 0):
            raise SpecError("column is a whole number from 0")

    def _selection_json(self) -> dict[str, Any]:
        obj: dict[str, Any] = {"dataset": self.dataset}
        if self.column is not None:
            obj["column"] = self.column
        if self.field is not None:
            obj["field"] = self.field
        return obj

    def _make_core(self, path: str) -> "_Core":
        return _Hdf5Core(self, path)


@dataclass(frozen=True)
class Npy(_ArraySpec):
    """A 1-D `.npy` file."""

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
    """Values of one plain numeric type in a binary file: from `offset`
    bytes, `stride` bytes apart (default: packed)."""

    file: File
    dtype: str
    offset: int | None = None
    stride: int | None = None
    rows: tuple[int, int] | None = None
    check: BlockCheck | None = None
    kind = "raw"

    def __post_init__(self) -> None:
        self._validate_common()
        try:
            dtype = np.dtype(self.dtype)
        except TypeError as error:
            raise SpecError(f"{self.dtype!r} is not a numpy type") from error
        if dtype.kind not in "fiub" or dtype.fields is not None or dtype.subdtype is not None:
            raise SpecError(f"a raw array's dtype is a plain number type, not {self.dtype!r}")
        if self.offset is not None and self.offset < 0:
            raise SpecError("offset cannot be negative")
        if self.stride is not None and self.stride < dtype.itemsize:
            raise SpecError(f"stride {self.stride} is less than the {dtype.itemsize}-byte item size")

    def _selection_json(self) -> dict[str, Any]:
        obj: dict[str, Any] = {"dtype": self.dtype}
        if self.offset is not None:
            obj["offset"] = self.offset
        if self.stride is not None:
            obj["stride"] = self.stride
        return obj

    def _identity_selection(self) -> dict[str, Any]:
        # Checked, the hashed values say what is held: byte order and layout
        # are how it is stored, not what it is.
        if self.check is not None:
            return {"dtype": type_name(np.dtype(self.dtype))}
        return self._selection_json()

    def _make_core(self, path: str) -> "_Core":
        return _RawCore(self, path, np.dtype(self.dtype), self.offset or 0, self.stride)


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


class _Core:
    """Reads file rows, verifies blocks and watches the file (section 6)."""

    strings = False
    dtype: np.dtype
    file_rows: int

    def __init__(self, spec: _ArraySpec, path: str) -> None:
        self.spec = spec
        self.path = path
        try:
            before = _stat(path)
        except FileNotFoundError as error:
            raise SourceMissingError(f"{path} is not there") from error
        self._open()
        try:
            after = _stat(path)
            if after != before:
                raise SourceChangedError(f"{path} changed while it was being opened")
            self._stat = after
            self.extent = spec.rows if spec.rows is not None else (0, self.file_rows)
            if self.extent[1] > self.file_rows:
                raise SourceChangedError(f"{self._where()} holds {self.file_rows} rows, not the {self.extent[1]} the spec reads")
            if spec.check is not None and type_name(self.dtype) != spec.check.dtype:
                raise SourceChangedError(f"{self._where()} holds {type_name(self.dtype)} values, not the {spec.check.dtype} "
                                         "its check was made from")
        except BaseException:
            self.close()
            raise
        self._verified: set[int] = set()

    def _where(self) -> str:
        return self.path

    # Kind-specific.
    def _open(self) -> None:
        raise NotImplementedError

    def read_file(self, start: int, end: int) -> np.ndarray:
        raise NotImplementedError

    def _holds(self, end: int) -> bool:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    @property
    def length(self) -> int:
        return self.extent[1] - self.extent[0]

    def _watch(self) -> None:
        try:
            now = _stat(self.path)
        except FileNotFoundError as error:
            raise SourceChangedError(f"{self.path} is gone") from error
        if now == self._stat:
            return
        if self.spec.rows is None:
            raise SourceChangedError(f"{self.path} changed after it was opened")
        if now.inode != self._stat.inode:
            raise SourceChangedError(f"{self.path} was replaced after it was opened")
        if not self._holds(self.extent[1]):
            raise SourceChangedError(f"{self._where()} no longer holds the {self.extent[1]} rows the spec reads")
        self._stat = now
        self._verified.clear()

    def read(self, start: int, end: int) -> np.ndarray:
        if not (isinstance(start, (int, np.integer)) and isinstance(end, (int, np.integer)) and 0 <= start <= end <= self.length):
            raise IndexError(f"rows {start} to {end} are not within the array's {self.length}")
        self._watch()
        first = self.extent[0] + int(start)
        last = self.extent[0] + int(end)
        check = self.spec.check
        if check is None or last == first:
            return self.read_file(first, last)
        pieces = []
        for number in range(first // BLOCK_ROWS, (last - 1) // BLOCK_ROWS + 1):
            block = check.blocks[number - check.first_block]
            block_start = number * BLOCK_ROWS
            block_end = block_start + block.rows
            low, high = max(first, block_start), min(last, block_end)
            if number in self._verified:
                pieces.append(self.read_file(low, high))
                continue
            values = self.read_file(block_start, block_end)
            if len(values) != block.rows or hash_values(values) != block.sha256:
                raise SourceChangedError(f"block {number} of {self._where()} (rows {block_start} to {block_end}) "
                                         "is not what its check says")
            self._verified.add(number)
            pieces.append(values[low - block_start:high - block_start])
        return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)


class _RawCore(_Core):
    def __init__(self, spec: _ArraySpec, path: str, dtype: np.dtype, offset: int, stride: int | None) -> None:
        self.dtype = dtype
        self._offset = offset
        self._stride = stride if stride is not None else dtype.itemsize
        super().__init__(spec, path)

    def _count(self, size: int) -> int:
        usable = size - self._offset - self.dtype.itemsize
        return 0 if usable < 0 else usable // self._stride + 1

    def _open(self) -> None:
        self._handle = open(self.path, "rb")
        self.file_rows = self._count(os.fstat(self._handle.fileno()).st_size)

    def _holds(self, end: int) -> bool:
        return self._count(os.stat(self.path).st_size) >= end

    def read_file(self, start: int, end: int) -> np.ndarray:
        count = end - start
        if count <= 0:
            return np.empty(0, dtype=self.dtype)
        itemsize = self.dtype.itemsize
        self._handle.seek(self._offset + start * self._stride)
        data = self._handle.read((count - 1) * self._stride + itemsize)
        available = 0 if len(data) < itemsize else min(count, (len(data) - itemsize) // self._stride + 1)
        if self._stride == itemsize:
            values = np.frombuffer(data, dtype=self.dtype, count=available)
        else:
            values = np.ndarray((available,), dtype=self.dtype, buffer=data, strides=(self._stride,))
        return values.copy()

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle is not None:
            handle.close()


class _NpyCore(_RawCore):
    def __init__(self, spec: _ArraySpec, path: str) -> None:
        shape, dtype, offset = self._header(path)
        self._shape = shape
        super().__init__(spec, path, dtype, offset, None)

    @staticmethod
    def _header(path: str) -> tuple[tuple[int, ...], np.dtype, int]:
        fmt = np.lib.format
        if not os.path.exists(path):
            raise SourceMissingError(f"{path} is not there")
        with open(path, "rb") as handle:
            try:
                version = fmt.read_magic(handle)
                if version == (1, 0):
                    shape, _fortran, dtype = fmt.read_array_header_1_0(handle)
                else:
                    shape, _fortran, dtype = fmt.read_array_header_2_0(handle)
            except ValueError as error:
                raise SourceChangedError(f"{path} is not a .npy file: {error}") from error
            offset = handle.tell()
        if len(shape) != 1:
            raise SourceChangedError(f"{path} holds a {len(shape)}-D array; a .npy array is 1-D")
        if dtype.hasobject or dtype.fields is not None or dtype.kind not in "fiub":
            raise SourceChangedError(f"{path} holds {dtype} values; a .npy array holds plain numbers")
        return shape, dtype, offset

    def _open(self) -> None:
        super()._open()
        if self.file_rows < self._shape[0]:
            raise SourceChangedError(f"{self.path} is shorter than its header's {self._shape[0]} values")
        self.file_rows = self._shape[0]

    def _holds(self, end: int) -> bool:
        shape, _dtype, _offset = self._header(self.path)
        return shape[0] >= end and super()._holds(end)


def _h5py() -> Any:
    try:
        import h5py
    except ImportError as error:
        raise Error("reading HDF5 needs h5py: pip install 'seriessource[hdf5]'") from error
    return h5py


class _Hdf5Core(_Core):
    def _where(self) -> str:
        spec = self.spec
        selection = f"[:, {spec.column}]" if spec.column is not None else f"[{spec.field!r}]" if spec.field is not None else ""
        return f"{self.path}:{spec.dataset}{selection}"

    def _open(self) -> None:
        h5py = _h5py()
        spec = self.spec
        self._file = h5py.File(self.path, "r")
        if spec.dataset not in self._file or not isinstance(self._file[spec.dataset], h5py.Dataset):
            raise SourceChangedError(f"{self.path} has no dataset {spec.dataset}")
        dataset = self._file[spec.dataset]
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
        self.strings = h5py.check_string_dtype(dtype) is not None
        if not self.strings and (dtype.fields is not None or dtype.kind not in "fiub"):
            raise SourceChangedError(f"{self._where()} holds {dtype} values, not numbers or strings")
        self.dtype = np.dtype(object) if self.strings else dtype
        self._dataset = dataset
        self.file_rows = int(dataset.shape[0])

    def _holds(self, end: int) -> bool:
        return int(self._dataset.shape[0]) >= end

    def read_file(self, start: int, end: int) -> np.ndarray:
        end = min(end, int(self._dataset.shape[0]))
        if end <= start:
            return np.empty(0, dtype=self.dtype)
        spec = self.spec
        if self.strings:
            view = self._dataset.asstr()
            values = view[start:end, spec.column] if spec.column is not None else view[start:end]
            if spec.field is not None:
                values = values[spec.field]
            return np.asarray([value.rstrip("\x00") for value in np.asarray(values).tolist()], dtype=object)
        if spec.field is not None:
            return np.asarray(self._dataset.fields(spec.field)[start:end])
        if spec.column is not None:
            return np.asarray(self._dataset[start:end, spec.column])
        return np.asarray(self._dataset[start:end])

    def close(self) -> None:
        handle = getattr(self, "_file", None)
        if handle is not None:
            handle.close()


class _Reader:
    def __init__(self, core: _Core) -> None:
        self._core = core

    @property
    def length(self) -> int:
        return self._core.length

    def iter_blocks(self, block_size: int) -> Iterator[np.ndarray]:
        length = self.length
        for offset in range(0, length, block_size):
            yield self._core.read(offset, min(offset + block_size, length))

    def close(self) -> None:
        self._core.close()

    def __enter__(self) -> Any:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class ArrayReader(_Reader):
    """An `ArraySource` over a level-1 spec's numbers."""

    @property
    def dtype(self) -> np.dtype:
        return self._core.dtype.newbyteorder("=")

    def read_range(self, start: int, end: int) -> np.ndarray:
        return self._core.read(start, end)


class StringReader(_Reader):
    """A `StringSource` over a level-1 spec's strings."""

    def read_strings(self, start: int, end: int) -> np.ndarray:
        return self._core.read(start, end)
