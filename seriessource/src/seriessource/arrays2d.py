"""Level 1, two dimensions: `Array2D`, one whole 2-D array in one file
(doc/seriessource.md, section 18.1).

Kinds: `hdf5` (a dataset of exactly two dimensions), `npy` (C order), `raw`
(packed, row after row, from an offset) and `image` (a PNG, TIFF or JPEG
file, decoded with Pillow, one channel). An `Array2D` is not an `ArraySpec`:
nothing taking a column takes one. Its values are read, checked and
converted as a 1-D array of its values in C order would be, so its checks
are blocks of 65,536 values, and the 1-D readers' machinery (blocks verified
once and kept, the file watched) does the work.
"""

from __future__ import annotations

import dataclasses
import os
import re
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from . import fetching as _fetching
from .arrays import (
    _RAW_DTYPE,
    _SHA256,
    Block,
    BlockCheck,
    _all_safe,
    _check_within,
    _Core,
    _expect_object,
    _h5py,
    _Hdf5Core,
    _NpyCore,
    _optional,
    _os_error,
    _plain_int,
    _RawCore,
    _required,
    _stat,
    _state,
    check_confine,
)
from .canonical import digest
from .errors import Error, SourceChangedError, SpecError
from .files import File, FilePattern, SelfFile, Url, as_file, file_from_json, file_to_json
from .hashing import BLOCK_ROWS, type_name

KINDS = ("hdf5", "npy", "raw", "image")

# The value types an Array2D holds (no float16, strings or compounds).
VALUE_TYPES = ("f4", "f8", "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "b1")

# The column types an Array2D may be opened as (section 18.1).
OPEN_TYPES = ("double", "integer", "natural", "boolean", "category")

# Image files read (by content, not by name), and Pillow's modes of one
# channel. Others have several channels, of which `channel` names one.
IMAGE_FORMATS = ("PNG", "TIFF", "JPEG")
_ONE_CHANNEL = ("1", "L", "I", "F", "I;16", "I;16L", "I;16B", "I;16N")
_PALETTE = ("P", "PA")

_MAX_VALUES = 2**53


def _shape_ok(shape: Any, where: str) -> tuple[int, int]:
    if isinstance(shape, (str, bytes)) or not hasattr(shape, "__len__") or len(shape) != 2 or \
            not all(_plain_int(v) for v in shape):
        raise SpecError(f"{where}: shape is (rows, columns), two whole numbers, not {shape!r}")
    rows, columns = int(shape[0]), int(shape[1])
    if rows < 1 or columns < 1:
        raise SpecError(f"{where}: shape {(rows, columns)} has a zero or less; an Array2D has at least one row and "
                        "one column")
    if rows * columns >= _MAX_VALUES:
        raise SpecError(f"{where}: shape {(rows, columns)} is 2^53 values or more")
    return rows, columns


# --- checks -------------------------------------------------------------------


@dataclass(frozen=True)
class ValueBlock:
    """One block of an `Array2D`'s check: `values` values (65,536, the last
    1 to 65,536) and their SHA-256."""

    values: int
    sha256: str

    def __post_init__(self) -> None:
        if not _plain_int(self.values):
            raise SpecError("a block's values is a whole number")
        object.__setattr__(self, "values", int(self.values))
        if not isinstance(self.sha256, str) or not _SHA256.match(self.sha256):
            raise SpecError("a block's sha256 is 64 lower-case hex digits")


@dataclass(frozen=True)
class ValueCheck:
    """Hashes of an `Array2D`'s values in C order, in blocks of 65,536 from
    the first: block k holds values 65,536·k to 65,536·(k+1), the last
    shorter (section 18.1). No `firstBlock`: the array is always whole."""

    dtype: str
    blocks: tuple[ValueBlock, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "blocks", tuple(self.blocks))
        if self.dtype not in VALUE_TYPES:
            raise SpecError(f"an Array2D check's dtype is one of {', '.join(VALUE_TYPES)}, not {self.dtype!r}")
        if not self.blocks:
            raise SpecError("an Array2D check has at least one block: an Array2D has at least one value")
        for index, block in enumerate(self.blocks):
            if not isinstance(block, ValueBlock):
                raise SpecError("an Array2D check's blocks are ValueBlocks")
            last = index == len(self.blocks) - 1
            if not (0 < block.values <= BLOCK_ROWS) or (not last and block.values != BLOCK_ROWS):
                raise SpecError(f"block {index} of a check has {block.values} values; every block but the last has "
                                f"{BLOCK_ROWS}, the last 1 to {BLOCK_ROWS}")

    @property
    def values(self) -> int:
        """How many values it covers."""
        return (len(self.blocks) - 1) * BLOCK_ROWS + self.blocks[-1].values

    def flat(self) -> BlockCheck:
        """The same check as a 1-D array's: blocks of rows from block 0."""
        return BlockCheck(self.dtype, 0, tuple(Block(b.values, b.sha256) for b in self.blocks))

    @classmethod
    def from_flat(cls, check: BlockCheck) -> "ValueCheck":
        return cls(check.dtype, tuple(ValueBlock(b.rows, b.sha256) for b in check.blocks))

    def identity_json(self) -> dict[str, Any]:
        return {"dtype": self.dtype, "blocks": [[b.values, b.sha256] for b in self.blocks]}

    def to_json(self) -> dict[str, Any]:
        return {"kind": "blocks", "dtype": self.dtype,
                "blocks": [{"values": b.values, "sha256": b.sha256} for b in self.blocks]}

    @classmethod
    def from_json(cls, obj: Any) -> "ValueCheck":
        _expect_object(obj, "an Array2D check", {"kind", "dtype", "blocks"})
        if obj.get("kind") != "blocks":
            raise SpecError(f"a check's kind is 'blocks', not {obj.get('kind')!r}")
        blocks = []
        for entry in _required(obj, "blocks", list, "check"):
            _expect_object(entry, "a block of an Array2D check", {"values", "sha256"})
            blocks.append(ValueBlock(_required(entry, "values", int, "block"), _required(entry, "sha256", str, "block")))
        return cls(_required(obj, "dtype", str, "check"), tuple(blocks))


# --- the spec -------------------------------------------------------------------


@dataclass(frozen=True)
class Array2D:
    """A level-1 spec of one whole 2-D array in one file (section 18.1).
    Made with `Array2D.hdf5(file, dataset)`, `Array2D.npy(file)`,
    `Array2D.raw(file, dtype=, shape=, offset=)` or `Array2D.image(file,
    channel=)`. `shape` is (rows, columns), in C order: given, it must be
    the file's; `checked()` always sets it, with `check`."""

    kind: str
    file: File
    dataset: str | None = None
    dtype: str | None = None
    shape: tuple[int, int] | None = None
    offset: int | None = None
    channel: str | None = None
    check: ValueCheck | None = None
    # The folder of the document it was loaded from with confine= (ss.load):
    # its file must lie within it. Not saved, not compared.
    _confined: str | None = dataclasses.field(default=None, compare=False, repr=False)

    # -- making

    @classmethod
    def hdf5(cls, file: Any, dataset: str, *, shape: Any = None, check: ValueCheck | None = None) -> "Array2D":
        """A dataset of exactly two dimensions of an HDF5 file."""
        return cls("hdf5", file, dataset=dataset, shape=shape, check=check)

    @classmethod
    def npy(cls, file: Any, *, shape: Any = None, check: ValueCheck | None = None) -> "Array2D":
        """A 2-D `.npy` file in C order."""
        return cls("npy", file, shape=shape, check=check)

    @classmethod
    def raw(cls, file: Any, dtype: str, shape: Any, *, offset: int | None = None,
            check: ValueCheck | None = None) -> "Array2D":
        """Values of `dtype` (with its byte order, such as "<u2"), packed row
        after row from byte `offset` (default 0)."""
        return cls("raw", file, dtype=dtype, shape=shape, offset=offset, check=check)

    @classmethod
    def image(cls, file: Any, *, channel: str | None = None, shape: Any = None,
              check: ValueCheck | None = None) -> "Array2D":
        """A PNG, TIFF or JPEG image of one channel, or one `channel` ("R",
        "G", "B", "A"...) of an image of several; read with Pillow
        (`seriessource[images]`). Row 0 is the top of the image."""
        return cls("image", file, shape=shape, channel=channel, check=check)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise SpecError(f"an Array2D's kind is one of {', '.join(KINDS)}, not {self.kind!r}")
        object.__setattr__(self, "file", as_file(self.file))
        where = f"{self.kind} Array2D"
        allowed = {"hdf5": {"dataset"}, "npy": set(), "raw": {"dtype", "offset"}, "image": {"channel"}}[self.kind]
        for name in ("dataset", "dtype", "offset", "channel"):
            if getattr(self, name) is not None and name not in allowed:
                raise SpecError(f"{where}: {name} is not one of its fields")
        if self.kind == "hdf5":
            if not isinstance(self.dataset, str) or not self.dataset.strip("/"):
                raise SpecError(f"{where}: dataset is the dataset's name")
            object.__setattr__(self, "dataset", "/" + "/".join(part for part in self.dataset.split("/") if part))
        if self.kind == "raw":
            if not isinstance(self.dtype, str) or not _RAW_DTYPE.match(self.dtype):
                raise SpecError(f"{where}: dtype is a plain number type with its byte order, such as '<f4', '>i2' or "
                                f"'|u1', not {self.dtype!r}")
            if self.shape is None:
                raise SpecError(f"{where}: a raw file needs its shape, (rows, columns)")
            if self.offset is not None and (not _plain_int(self.offset) or self.offset < 0):
                raise SpecError(f"{where}: offset is a whole number of bytes from 0")
            if self.offset is not None:
                object.__setattr__(self, "offset", int(self.offset))
        if self.kind == "image" and self.channel is not None and (not isinstance(self.channel, str) or not self.channel):
            raise SpecError(f"{where}: channel names one of the image's channels, such as \"R\"")
        if self.shape is not None:
            object.__setattr__(self, "shape", _shape_ok(self.shape, where))
        if self.check is not None:
            if not isinstance(self.check, ValueCheck):
                raise SpecError(f"{where}: check is an ss.ValueCheck")
            if self.shape is None:
                raise SpecError(f"{where}: a check goes with the shape it was made from")
            rows, columns = self.shape
            if self.check.values != rows * columns:
                raise SpecError(f"{where}: its check covers {self.check.values} values; shape {self.shape} has "
                                f"{rows * columns}")
            if self.kind == "raw" and self.check.dtype != type_name(np.dtype(self.dtype)):
                raise SpecError(f"{where}: a raw array of {self.dtype} cannot have a check made from "
                                f"{self.check.dtype} values")
        _all_safe(self.to_json(), where)

    # -- JSON

    def _selection_json(self) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for name in ("dataset", "dtype", "offset", "channel"):
            if getattr(self, name) is not None:
                obj[name] = getattr(self, name)
        return obj

    def to_json(self, *, base: str | os.PathLike[str] | None = None,
                self_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
        """The JSON form: paths relative to `base` where they can be, the file
        `self_path` as self, and only the fields that were set."""
        obj: dict[str, Any] = {"kind": self.kind, "file": file_to_json(self.file, base=base, self_path=self_path)}
        obj.update(self._selection_json())
        if self.shape is not None:
            obj["shape"] = list(self.shape)
        if self.check is not None:
            obj["check"] = self.check.to_json()
        return obj

    # -- identity (section 7.5)

    def _identity_selection(self) -> dict[str, Any]:
        """What is selected from the file, defaults filled in. Checked, a raw
        file's byte order and offset are how it is stored, not what it holds."""
        if self.kind == "raw":
            if self.check is not None:
                return {"dtype": type_name(np.dtype(self.dtype))}
            return {"dtype": self.dtype, "offset": int(self.offset or 0)}
        return self._selection_json()

    def identity(self, dtype: str | None = None) -> str:
        """What the array holds, read as `dtype` (one of `OPEN_TYPES`, or
        None for its values as stored), as a SHA-256 hex digest: its kind,
        selection, shape and blocks when checked, never its path; unchecked,
        the file's state now (its path, size, times), not opened."""
        _open_type(dtype)
        obj: dict[str, Any] = {"kind": self.kind, "selection": self._identity_selection(),
                               "shape": None if self.shape is None else list(self.shape)}
        if self.check is not None:
            obj["content"] = {"check": self.check.identity_json()}
        elif isinstance(self.file, Url):
            obj["content"] = {"sha256": self.file.sha256}
        else:
            path = os.path.realpath(self._local_path())
            try:
                obj["content"] = _state(path, _stat(path))
            except OSError as error:
                raise _os_error(path, error, "looked at") from error
        if dtype is not None:
            obj["readAs"] = {"dtype": "integer" if dtype == "category" else dtype}
        return digest(obj)

    # -- files

    def urls(self) -> list[Url]:
        """The `url` file it reads, if it reads one (section 5.5)."""
        return [self.file] if isinstance(self.file, Url) else []

    def _local_path(self) -> str:
        if isinstance(self.file, FilePattern):
            raise SpecError(f"{self.file} is a template's file pattern; an Array2D is read from one file")
        if isinstance(self.file, SelfFile):
            raise SpecError("this spec names the file holding it, which is not known here: load it from that file")
        if isinstance(self.file, Url):
            return str(_fetching.local_copy(self.file, whole=True))
        if self._confined is not None:
            _check_within(self.file.path, self._confined)
        return self.file.path

    def _has_extent(self) -> bool:
        """Checked: what signing, bundling and verifying need."""
        return self.check is not None

    # -- reading

    def _core(self) -> "_Core":
        path = self._local_path()
        flat = _Flat(self)
        if self.kind == "hdf5":
            return _Hdf52DCore(flat, path)
        if self.kind == "npy":
            return _Npy2DCore(flat, path)
        if self.kind == "raw":
            return _Raw2DCore(flat, path)
        return _ImageCore(flat, path)

    def open(self, dtype: str | None = None) -> "Array2DReader":
        """An `Array2DReader`: its values as the file holds them, or, with
        `dtype` (double, integer, natural, boolean or category), as a
        column of that type gives them (section 7.1), cell by cell. Checks
        are verified as blocks are read."""
        _open_type(dtype)
        core = self._core()
        if dtype is not None:
            try:
                core.set_type(dtype, False)
            except BaseException:
                core.close()
                raise
        return Array2DReader(core)

    def checked(self) -> "Array2D":
        """The same spec with its shape and block checks, from reading the
        file once. A spec already checked is verified against its check,
        block by block, and returned as it is."""
        core = self._core()
        try:
            if self.check is not None:
                for _block in core.iter_read(0, core.length, BLOCK_ROWS):
                    pass
                core.watch()
                return self
            fields = core.make_check()
            core.watch()
            shape = core.shape
        finally:
            core.close()
        return replace(self, shape=shape, check=ValueCheck.from_flat(fields["check"]))


def _open_type(dtype: str | None) -> None:
    if dtype is not None and dtype not in OPEN_TYPES:
        raise SpecError(f"an Array2D opens as one of {', '.join(OPEN_TYPES)}, not {dtype!r}")


def array2d_from_json(obj: Any, *, base: str | os.PathLike[str] | None = None,
                      self_path: str | os.PathLike[str] | None = None, confine: bool | str = False) -> Array2D:
    """Reads an `Array2D`'s JSON form (as `array_from_json` reads a column's)."""
    _expect_object(obj, "an Array2D", {"kind", "file", "dataset", "dtype", "shape", "offset", "channel", "check"})
    _all_safe(obj, "Array2D")
    kind = obj.get("kind")
    if kind not in KINDS:
        raise SpecError(f"an Array2D's kind is one of {', '.join(KINDS)}, not {kind!r}")
    check_confine(confine)
    confined = confine is True or (confine == "checked" and obj.get("check") is None)
    if confined and base is None:
        raise SpecError("confine keeps files within the folder of the document read: give base")
    where = f"{kind} Array2D"
    shape = _optional(obj, "shape", list, where)
    made = Array2D(kind, file_from_json(obj.get("file"), base=base, self_path=self_path, confine=confined),
                   dataset=_optional(obj, "dataset", str, where), dtype=_optional(obj, "dtype", str, where),
                   shape=None if shape is None else tuple(shape), offset=_optional(obj, "offset", int, where),
                   channel=_optional(obj, "channel", str, where),
                   check=None if obj.get("check") is None else ValueCheck.from_json(obj["check"]))
    return replace(made, _confined=os.path.realpath(os.fspath(base))) if confined else made


# --- reading: the 1-D cores, over the values in C order ---------------------------------


class _Flat:
    """An `Array2D` as the 1-D cores see it: one array of its values in C
    order, never growing."""

    unit = None

    def __init__(self, array: Array2D) -> None:
        self.array = array
        self.file = array.file
        self.rows = None if array.shape is None else (0, array.shape[0] * array.shape[1])
        self.check = None if array.check is None else array.check.flat()

    def _has_extent(self) -> bool:
        return True


class _Core2D:
    """What every Array2D core shares; `shape` is set by `_open`."""

    may_grow = False  # an Array2D never grows: any change raises
    _counted = "values"
    shape: tuple[int, int]

    def _extent(self: Any) -> tuple[int, int]:
        array = self.spec.array
        rows, columns = self.shape
        if rows < 1 or columns < 1:
            raise SourceChangedError(f"{self._where()} is {rows} × {columns}: an Array2D has at least one row and "
                                     "one column")
        if array.shape is not None and array.shape != self.shape:
            raise SourceChangedError(f"{self._where()} is {rows} × {columns}, not the {array.shape[0]} × "
                                     f"{array.shape[1]} its spec says")
        if array.check is not None and type_name(self.stored_dtype) != array.check.dtype:
            raise SourceChangedError(f"{self._where()} holds {type_name(self.stored_dtype)} values, not the "
                                     f"{array.check.dtype} its check was made from")
        return 0, rows * columns

    def _place(self: Any, index: int) -> str:
        row, column = divmod(index, self.shape[1])
        return f"row {row}, column {column}"


def _number_type(dtype: np.dtype, where: str) -> None:
    """An Array2D holds plain numbers or booleans (section 18.1)."""
    if dtype.fields is not None or dtype.hasobject or dtype.kind not in "fiub" or \
            type_name(dtype) not in VALUE_TYPES:
        raise SourceChangedError(f"{where} holds {dtype} values; an Array2D holds numbers (f4, f8, i1 to i8, u1 to "
                                 "u8) or booleans")


class _Raw2DCore(_Core2D, _RawCore):
    def __init__(self, spec: _Flat, path: str) -> None:
        array = spec.array
        super().__init__(spec, path, np.dtype(array.dtype), int(array.offset or 0), None)

    def _open(self) -> None:
        self._handle = open(self.path, "rb")
        self.shape = self.spec.array.shape
        rows, columns = self.shape
        size = os.fstat(self._handle.fileno()).st_size
        needed = self._offset + rows * columns * self.stored_dtype.itemsize
        if size < needed:
            raise SourceChangedError(f"{self.path} is {size} bytes; a {rows} × {columns} array of {self.spec.array.dtype} "
                                     f"from byte {self._offset} needs {needed}")
        self.file_rows = rows * columns


class _Npy2DCore(_Core2D, _NpyCore):
    def _open(self) -> None:
        fmt = np.lib.format
        self._handle = open(self.path, "rb")
        try:
            version = fmt.read_magic(self._handle)
            shape, fortran, dtype = fmt._read_array_header(self._handle, version)
        except (ValueError, SyntaxError) as error:
            raise SourceChangedError(f"{self.path} is not a .npy file: {error}") from error
        if len(shape) != 2:
            raise SourceChangedError(f"{self.path} holds a {len(shape)}-D array; an Array2D is 2-D" +
                                     (" (a 1-D .npy is a column: ss.Npy)" if len(shape) == 1 else ""))
        _number_type(dtype, self.path)
        if fortran and shape[0] > 1 and shape[1] > 1:
            raise SourceChangedError(f"{self.path} is in Fortran order: save np.ascontiguousarray(a), or describe it "
                                     f"as raw with its shape reversed, ({shape[1]}, {shape[0]}): its transpose")
        self.stored_dtype, self._offset = dtype, self._handle.tell()
        self.shape = (int(shape[0]), int(shape[1]))
        self.file_rows = self.shape[0] * self.shape[1]
        size = os.fstat(self._handle.fileno()).st_size
        if size < self._offset + self.file_rows * dtype.itemsize:
            raise SourceChangedError(f"{self.path} is shorter than its header's {self.file_rows} values")


class _Hdf52DCore(_Core2D, _Hdf5Core):
    def _where(self) -> str:
        return f"{self.path}:{self.spec.array.dataset}"

    def _open(self) -> None:
        h5py = _h5py()
        name = self.spec.array.dataset
        with open(self.path, "rb"):  # a plain error for a folder or a file that cannot be read
            pass
        try:
            self._file = h5py.File(self.path, "r")
        except OSError as error:
            raise SourceChangedError(f"{self.path} is not an HDF5 file: {error}") from error
        try:
            dataset = self._file.get(name)
        except (KeyError, OSError) as error:
            raise SourceChangedError(f"{self.path}:{name} cannot be reached: {error}") from error
        if not isinstance(dataset, h5py.Dataset):
            raise SourceChangedError(f"{self.path} has no dataset {name}")
        if dataset.file.id != self._file.id:
            raise SourceChangedError(f"{self.path}:{name} is in another file, {dataset.file.filename}, which is not "
                                     "watched")
        if dataset.external or dataset.is_virtual:
            raise SourceChangedError(f"{self.path}:{name} keeps its data in other files, which are not watched")
        if dataset.ndim != 2:
            raise SourceChangedError(f"{self.path}:{name} is {dataset.ndim}-D: an Array2D is a 2-D dataset" +
                                     (" (a 1-D one is a column: ss.Hdf5)" if dataset.ndim == 1 else ""))
        dtype = dataset.dtype
        if h5py.check_enum_dtype(dtype) is not None:
            raise SourceChangedError(f"{self.path}:{name} is an enum: store it as plain integers, and give the image "
                                     "categories")
        if h5py.check_string_dtype(dtype) is not None:
            raise SourceChangedError(f"{self.path}:{name} holds strings; an Array2D holds numbers or booleans")
        _number_type(dtype, f"{self.path}:{name}")
        self.stored_dtype = dtype
        self._dataset = dataset
        self.shape = (int(dataset.shape[0]), int(dataset.shape[1]))
        self.file_rows = self.shape[0] * self.shape[1]

    def _read_file(self, start: int, end: int) -> np.ndarray:
        """Values `start` to `end` in C order: the rows they lie in, only the
        part of the first and last that is needed."""
        columns = self.shape[1]
        end = min(end, self.file_rows)
        if end <= start:
            return np.empty(0, dtype=self._file_dtype)
        first, last = start // columns, (end - 1) // columns
        if first == last:
            values = np.asarray(self._dataset[first, start - first * columns:end - first * columns])
        else:
            pieces = [np.asarray(self._dataset[first, start - first * columns:])]
            if last > first + 1:
                pieces.append(np.asarray(self._dataset[first + 1:last]).reshape(-1))
            pieces.append(np.asarray(self._dataset[last, :end - last * columns]))
            values = np.concatenate(pieces)
        if values.dtype.kind == "b":
            return np.ascontiguousarray(values).view(np.uint8)
        return values.astype(self._file_dtype, copy=False)


def _pillow() -> Any:
    try:
        from PIL import Image
    except ImportError as error:
        raise Error("reading image files needs Pillow: pip install 'seriessource[images]'") from error
    return Image


def _rawmodes(image: Any) -> list[str]:
    """The raw modes Pillow decodes the file's tiles from."""
    modes = []
    for tile in image.tile or ():
        args = tile[3]
        mode = args[0] if isinstance(args, tuple) and args else args
        if isinstance(mode, str):
            modes.append(mode)
    return modes


def decode_image(path: str, channel: str | None) -> np.ndarray:
    """An image file's values, decoded by Pillow: a 2-D array, row 0 the
    top. Refused (SourceChangedError): files that are not PNG, TIFF or
    JPEG; several frames; palettes; several channels without `channel`;
    one channel with it; samples Pillow would narrow (16-bit colour) or
    wrap (unsigned 32-bit). Pillow's decompression-bomb limit
    (`PIL.Image.MAX_IMAGE_PIXELS`) is its own: past twice it, it raises."""
    Image = _pillow()
    try:
        image = Image.open(path, formats=list(IMAGE_FORMATS))
    except Image.DecompressionBombError as error:
        raise SourceChangedError(f"{path}: {error}") from error
    except Image.UnidentifiedImageError:
        raise SourceChangedError(f"{path} is not an image Pillow reads as {', '.join(IMAGE_FORMATS)}") from None
    with image:
        frames = getattr(image, "n_frames", 1)
        if frames != 1:
            raise SourceChangedError(f"{path} holds {frames} frames (a multi-page TIFF or an animation); an Array2D "
                                     "is one 2-D image")
        mode = image.mode
        if mode in _PALETTE:
            raise SourceChangedError(f"{path} is a palette image (mode {mode}): its pixels are indexes into a "
                                     "palette, not values; save it as one channel (L) or as colour (RGB) first")
        bands = image.getbands()
        rawmodes = _rawmodes(image)
        if mode not in _ONE_CHANNEL and any(re.search(r"16|32|F", raw) for raw in rawmodes):
            raise SourceChangedError(f"{path} holds more than 8 bits a sample in colour ({', '.join(rawmodes)}), "
                                     f"which Pillow reads as 8 (mode {mode}): store each channel as its own "
                                     "single-channel 16-bit image, or as .npy")
        if mode == "I" and any(re.fullmatch(r"I;32[BLN]?", raw) for raw in rawmodes):
            raise SourceChangedError(f"{path} holds unsigned 32-bit samples, which Pillow reads as signed (mode I): "
                                     "store them as .npy")
        if len(bands) == 1:
            if channel is not None:
                raise SourceChangedError(f"{path} has one channel (mode {mode}): leave channel out")
            image.load()
            values = np.asarray(image)
        else:
            if channel is None:
                raise SourceChangedError(f"{path} is {mode}, with channels {', '.join(bands)}: name one, such as "
                                         f"channel={bands[0]!r}")
            if channel not in bands:
                raise SourceChangedError(f"{path} is {mode}, with channels {', '.join(bands)}; not {channel!r}")
            values = np.asarray(image.getchannel(channel))
    if values.ndim != 2:
        raise SourceChangedError(f"{path} decodes to shape {values.shape}, not a 2-D array")
    _number_type(values.dtype, path)
    return values


class _ImageCore(_Core2D, _Core):
    """An image file, decoded whole when opened."""

    def _open(self) -> None:
        values = decode_image(self.path, self.spec.array.channel)
        self.stored_dtype = values.dtype
        self.shape = (int(values.shape[0]), int(values.shape[1]))
        flat = values.reshape(-1)
        # Pillow's booleans (mode 1) may be stored as 255: as 0 and 1, by value.
        flat = flat.astype(np.uint8) if flat.dtype.kind == "b" else flat.astype(flat.dtype.newbyteorder("="))
        self._values = np.ascontiguousarray(flat)
        self.file_rows = self.shape[0] * self.shape[1]

    def _read_file(self, start: int, end: int) -> np.ndarray:
        return self._values[start:min(end, self.file_rows)].copy()

    def _holds(self, end: int) -> bool:
        return end <= self.file_rows

    def _close(self) -> None:
        self._values = None


# --- the reader -------------------------------------------------------------------


def _region(value: Any, size: int, what: str) -> tuple[int, int]:
    """A slice of step 1 within 0 to `size`, negative numbers from the end:
    (start, stop). A step, an index or a slice past the edge raises."""
    if value is None:
        return 0, size
    if not isinstance(value, slice):
        raise TypeError(f"{what} is a slice, such as slice(100, 200), or None for all, not {value!r}")
    if value.step not in (None, 1):
        raise TypeError(f"{what}: a slice of step 1 (read the region and step it with numpy), not step {value.step!r}")
    bounds = []
    for bound, default in ((value.start, 0), (value.stop, size)):
        if bound is None:
            bounds.append(default)
            continue
        if not _plain_int(bound):
            raise TypeError(f"{what}: a slice of whole numbers, not {value!r}")
        bounds.append(int(bound) + size if bound < 0 else int(bound))
    start, stop = bounds
    if not 0 <= start <= stop <= size:
        raise IndexError(f"{what} {value.start}:{value.stop} is not within the array's {size}: never clipped")
    return start, stop


class Array2DReader:
    """An open `Array2D`: its `shape`, `dtype` (as given out: native byte
    order, booleans as uint8, or a column type's), and `read`."""

    def __init__(self, core: Any) -> None:
        self._core = core

    @property
    def shape(self) -> tuple[int, int]:
        return self._core.shape

    @property
    def dtype(self) -> np.dtype:
        return self._core.dtype

    def read(self, rows: slice | None = None, columns: slice | None = None) -> np.ndarray:
        """The region `rows` × `columns` (slices of step 1; None for all),
        as a new 2-D array. Every block it touches is verified: whole rows
        are read, so a narrow `columns` still reads its rows' blocks."""
        height, width = self.shape
        top, bottom = _region(rows, height, "rows")
        left, right = _region(columns, width, "columns")
        values = self._core.read(top * width, bottom * width).reshape(bottom - top, width)
        if left == 0 and right == width:
            return values
        return values[:, left:right].copy()

    def identity(self) -> str:
        """What this reader reads: its spec's identity (unchecked: the file as
        it is now)."""
        core = self._core
        with core._lock:
            core._check_open()
            core.watch()
            return core.spec.array.identity(core._as)

    def close(self) -> None:
        self._core.close()

    def __enter__(self) -> "Array2DReader":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


__all__ = ["Array2D", "Array2DReader", "ValueBlock", "ValueCheck", "array2d_from_json", "decode_image"]
