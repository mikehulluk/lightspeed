"""`ss.bundle`: a recording's files copied into one folder beside its
`.ssrec` (doc/seriessource.md, section 15.2).

Each file is copied up to its extent's end, so the copy holds exactly the
blocks the spec checks, and the copies are verified against those checks
before they are given their names: a failed bundle leaves nothing behind.
"""

from __future__ import annotations

import os
import posixpath
from dataclasses import replace
from typing import Any
from urllib.parse import unquote, urlsplit

import numpy as np

from .arrays import ArraySpec, Hdf5, Npy, Raw, _h5py, _os_error
from .csvarrays import CsvColumn
from .errors import Error, NotDownloaded, SourceChangedError, SpecError
from .files import EXTENSIONS, Path, Url, create_temporary
from .hashing import BLOCK_ROWS
from .recordings import RecordingSpec

_CHUNK = 16 << 20


def bundle(spec: RecordingSpec, folder: str | os.PathLike[str], stem: str) -> RecordingSpec:
    """Copies every file `spec` reads into `folder` (made if need be) and
    writes `<folder>/<stem>.ssrec` naming the copies by relative paths;
    returns that spec, which reads the copies.

    - Every array needs block checks and an extent (`spec.checked()`), or
      SpecError: they say what to copy and what the copy must hold.
    - Each file is copied once, however many arrays read it (a CSV's
      columns, an HDF5 file's datasets), up to the furthest extent's end
      of the arrays reading it: a CSV or raw file its first bytes, an
      `.npy` file its first rows under a header giving that count, an HDF5
      file the datasets the spec reads, each its first rows (all of a 2-D
      dataset's columns, all of a compound one's fields), and nothing else
      of it. Rows before an extent's start are kept, so `rows`, `bytes` and
      checks are unchanged, and so are `identity()` and `contentSha256`.
    - The copies are verified against the checks before anything is named:
      a source that does not match raises SourceChangedError.
    - A `url` file is copied from its download, which must be there
      (`ss.fetch(spec.urls())`), or NotDownloaded; the bundle names it by
      a path.
    - A copy is named as its source (a `url` by the last part of its path);
      two sources of one name are told apart as `name-2.ext`, `name-3.ext`.
    - A file already in `folder` under a name the bundle would write raises
      (`ss.Error`), before anything is copied: nothing is overwritten.
    - Every file is written under a temporary name and renamed once all are
      written and verified, the `.ssrec` last; on any error, every file the
      bundle wrote is removed.
    """
    if not isinstance(spec, RecordingSpec):
        raise SpecError(f"bundle takes a RecordingSpec, not {type(spec).__name__}")
    if not isinstance(stem, str) or not stem or stem in (".", "..") or "/" in stem or "\\" in stem:
        raise SpecError(f"the stem is a file name without folders, such as \"trial-07\", not {stem!r}")
    for table, number, kind, name, array in spec._arrays():
        if array.check is None or not array._has_extent():
            raise SpecError(f"a bundle copies what its block checks cover: table {table.name!r}, part {number}, "
                            f"{kind}[{name!r}] has none; use spec.checked()")
    spec.files()  # an ss.SELF not yet given its file raises
    folder = os.path.abspath(os.fspath(folder))
    document = os.path.join(folder, stem + EXTENSIONS["recording"])

    readers: dict[Any, list[ArraySpec]] = {}
    for _, _, _, _, array in spec._arrays():
        readers.setdefault(array.file, []).append(array)
    for file, arrays in readers.items():
        kinds = sorted({array.kind for array in arrays})
        if len(kinds) > 1:
            raise SpecError(f"{file} is read as {' and as '.join(kinds)}: a bundle copies a file read one way")
    used = {os.path.basename(document).lower()}
    finals: dict[Any, str] = {}
    for file in readers:
        finals[file] = os.path.join(folder, _unique(_name_of(file), used))
    for path in [*finals.values(), document]:
        if os.path.lexists(path):
            raise Error(f"{path} is already there: bundle into a folder without it (nothing was copied)")
    for file in readers:
        if isinstance(file, Url) and not file.downloaded():
            raise NotDownloaded(file.url, file.size_bytes, file.host)
    os.makedirs(folder, exist_ok=True)

    temporaries: dict[Any, str] = {}
    renamed: list[str] = []
    try:
        for file, arrays in readers.items():
            source = _source_path(file, arrays[0])
            handle, temporaries[file] = create_temporary(folder, os.path.basename(finals[file]))
            _copy(source, handle, temporaries[file], arrays)
        staged = spec._with_arrays(lambda a: replace(a, file=Path(temporaries[a.file]), _confined=None))
        try:
            staged.checked()  # every block of every copy, against the spec's checks
        except SourceChangedError as error:
            raise _not_bundled(error, temporaries, readers) from error
        for file, temporary in temporaries.items():
            os.replace(temporary, finals[file])
            renamed.append(finals[file])
        result = spec._with_arrays(lambda a: replace(a, file=Path(finals[a.file]), _confined=None))
        result.save(document)
    except BaseException:
        for path in [*temporaries.values(), *renamed]:
            if os.path.lexists(path):
                os.unlink(path)
        raise
    return result


def _name_of(file: Any) -> str:
    if isinstance(file, Url):
        name = posixpath.basename(unquote(urlsplit(file.url).path))
        name = name.replace("\\", "_")
        return name if name not in ("", ".", "..") else "download"
    return os.path.basename(file.path)


def _unique(name: str, used: set[str]) -> str:
    """`name`, or `stem-2.ext`, `stem-3.ext`... if it is taken (ignoring case,
    as some file systems do)."""
    stem, ext = os.path.splitext(name)
    candidate, count = name, 1
    while candidate.lower() in used:
        count += 1
        candidate = f"{stem}-{count}{ext}"
    used.add(candidate.lower())
    return candidate


def _source_path(file: Any, array: ArraySpec) -> str:
    """The local file to copy: the path (within its confinement), or a
    `url`'s download, which must be there."""
    if isinstance(file, Url) and not file.downloaded():  # deleted since it was looked for
        raise NotDownloaded(file.url, file.size_bytes, file.host)
    return array._local_path()


def _not_bundled(error: SourceChangedError, temporaries: dict[Any, str],
                 readers: dict[Any, list[ArraySpec]]) -> SourceChangedError:
    text = str(error)
    for file, temporary in temporaries.items():
        text = text.replace(temporary, str(file))
    found = SourceChangedError(f"{text}; so nothing was bundled")
    found.block = error.block
    return found


def _copy(source: str, handle: int, temporary: str, arrays: list[ArraySpec]) -> None:
    """Copies what `arrays` read of `source` into the open temporary file."""
    try:
        if isinstance(arrays[0], CsvColumn):
            _copy_bytes(source, handle, max(array.byte_range[1] for array in arrays))
        elif isinstance(arrays[0], Raw):
            _copy_bytes(source, handle, max(_raw_bytes(array) for array in arrays))
        elif isinstance(arrays[0], Npy):
            _copy_npy(source, handle, max(array.rows[1] for array in arrays))
        else:
            os.close(handle)
            handle = -1
            _copy_hdf5(source, temporary, arrays)
    except OSError as error:
        raise _os_error(source, error, "copied") from error
    finally:
        if handle != -1:
            try:
                os.close(handle)
            except OSError:
                pass


def _raw_bytes(array: Raw) -> int:
    """The bytes of a raw file its extent needs."""
    end = array.rows[1]
    if end == 0:
        return 0
    itemsize = np.dtype(array.dtype).itemsize
    stride = array.stride if array.stride is not None else itemsize
    return (array.offset or 0) + (end - 1) * stride + itemsize


def _copy_bytes(source: str, handle: int, size: int, start: int = 0) -> None:
    """`size` bytes of `source` from `start`, appended to `handle`, synced."""
    with open(source, "rb") as src:
        src.seek(start)
        left = size
        while left:
            data = src.read(min(left, _CHUNK))
            if not data:
                raise SourceChangedError(f"{source} ends {left} bytes short of the {size} the spec reads")
            _write_all(handle, data)
            left -= len(data)
    os.fsync(handle)


def _write_all(handle: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(handle, view):]


def _copy_npy(source: str, handle: int, rows: int) -> None:
    """An `.npy` file of the first `rows` values of `source`, of its type."""
    fmt = np.lib.format
    with open(source, "rb") as src:
        try:
            version = fmt.read_magic(src)
            shape, fortran, dtype = fmt._read_array_header(src, version)
        except (ValueError, SyntaxError) as error:
            raise SourceChangedError(f"{source} is not a .npy file: {error}") from error
        offset = src.tell()
    if len(shape) != 1 or shape[0] < rows:
        raise SourceChangedError(f"{source} holds shape {shape}, not the {rows} rows the spec reads")
    header = {"descr": fmt.dtype_to_descr(dtype), "fortran_order": False, "shape": (rows,)}
    out = os.fdopen(os.dup(handle), "wb")
    try:
        try:
            fmt.write_array_header_1_0(out, header)
        except ValueError:  # too long for version 1.0
            fmt.write_array_header_2_0(out, header)
        out.flush()
    finally:
        out.close()
    _copy_bytes(source, handle, rows * dtype.itemsize, offset)


def _copy_hdf5(source: str, temporary: str, arrays: list[ArraySpec]) -> None:
    """An HDF5 file of the datasets `arrays` read, each its first rows to
    the furthest extent's end, under the same names; nothing else."""
    h5py = _h5py()
    ends: dict[str, int] = {}
    for array in arrays:
        assert isinstance(array, Hdf5)
        ends[array.dataset] = max(ends.get(array.dataset, 0), array.rows[1])
    try:
        src = h5py.File(source, "r")
    except OSError as error:
        raise SourceChangedError(f"{source} is not an HDF5 file: {error}") from error
    with src, h5py.File(temporary, "w") as out:
        for name, end in ends.items():
            dataset = src.get(name)
            if not isinstance(dataset, h5py.Dataset) or dataset.ndim == 0 or dataset.shape[0] < end:
                raise SourceChangedError(f"{source} has no dataset {name} of at least {end} rows")
            copy = out.create_dataset(name, shape=(end, *dataset.shape[1:]), dtype=dataset.dtype)
            for start in range(0, end, BLOCK_ROWS):
                stop = min(start + BLOCK_ROWS, end)
                copy[start:stop] = dataset[start:stop]
        out.flush()
    with open(temporary, "rb+") as synced:
        os.fsync(synced.fileno())
