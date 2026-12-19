"""`ss.bundle`: a recording's files copied into one folder, and the
`.ssrec` naming the copies (doc/seriessource.md, section 15.2).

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

from .arrays import _h5py, _os_error, npy_header, open_hdf5
from .errors import Error, NotDownloaded, SourceChangedError, SpecError
from .files import Path, Url, create_temporary, require_extension
from .hashing import BLOCK_ROWS
from .recordings import RecordingSpec

_CHUNK = 16 << 20


def bundle(spec: RecordingSpec, folder: str | os.PathLike[str], document: str | os.PathLike[str], *,
           overwrite: bool = False) -> RecordingSpec:
    """Copies every file `spec` reads into `folder` (made if need be) and
    writes the `.ssrec` `document` naming the copies by paths relative to
    its own folder (`folder / "trial-07.ssrec"` puts it beside them);
    returns that spec, which reads the copies.

    - Every array needs block checks and an extent (`spec.checked()`), or
      SpecError: they say what to copy and what the copy must hold.
    - Each file is copied once, however many arrays read it (a CSV's
      columns, an HDF5 file's datasets), up to the furthest extent's end
      of the arrays reading it: a CSV or raw file its first bytes, an
      `.npy` file its first rows under a header giving that count, an HDF5
      file the datasets the spec reads, each its first rows (all of a 2-D
      dataset's columns, all of a compound one's fields), and nothing else
      of it. An image's array is copied whole: an image file as it is, an
      `.npy` its header and values, a raw file to its last value, an HDF5
      dataset all of it. Rows before an extent's start are kept, so `rows`, `bytes` and
      checks are unchanged, and so are `identity()` and `contentSha256`.
    - The copies are verified against the checks before anything is named:
      a source that does not match raises SourceChangedError.
    - A `url` file is copied from its download, which must be there
      (`ss.downloads.fetch(spec.urls())`), or NotDownloaded; the bundle names it by
      a path. A spec reading both `url` files and local files is refused
      (SpecError): a bundle is all local, and a spec of downloads alone
      can be kept as it is.
    - A copy is named after `document`'s stem, with its source's extension
      (`trial-07.ssrec` copies `run.h5` as `trial-07.h5`); more than one
      of one extension are told apart as `trial-07-2.h5`, `trial-07-3.h5`.
    - A file already in `folder` under a name the bundle would write, or at
      `document`, is a FileExistsError before anything is copied, unless
      `overwrite`.
    - Every file is written under a temporary name and renamed once all are
      written and verified, the `.ssrec` last; on any error, every file the
      bundle wrote is removed.
    """
    if not isinstance(spec, RecordingSpec):
        raise SpecError(f"bundle takes a RecordingSpec, not {type(spec).__name__}")
    document = os.path.abspath(os.fspath(document))
    require_extension(document, "recording", "a bundle's document")
    spec.require_checked("a bundle copies what its block checks cover")
    spec.files()  # an ss.SELF not yet given its file raises
    folder = os.path.abspath(os.fspath(folder))
    if not isinstance(overwrite, bool):
        raise TypeError(f"overwrite is True or False, not {overwrite!r}")

    readers: dict[Any, list[Any]] = {}
    for _, array in spec._every_array():
        readers.setdefault(array.file, []).append(array)
    for file, arrays in readers.items():
        kinds = sorted({array.kind for array in arrays})
        if len(kinds) > 1:
            raise SpecError(f"{file} is read as {' and as '.join(kinds)}: a bundle copies a file read one way")
    remote = sorted(str(f) for f in readers if isinstance(f, Url))
    local = sorted(str(f) for f in readers if not isinstance(f, Url))
    if remote and local:
        raise SpecError(f"this spec reads both downloads ({remote[0]}) and local files ({local[0]}): a bundle is of "
                        "one or the other")
    used = {os.path.basename(document).lower()} if os.path.dirname(document) == folder else set()
    stem = os.path.splitext(os.path.basename(document))[0]
    finals: dict[Any, str] = {}
    for file in readers:
        finals[file] = os.path.join(folder, _unique(stem + os.path.splitext(_name_of(file))[1], used))
    for path in [*finals.values(), document]:
        if not overwrite and os.path.lexists(path):
            raise FileExistsError(f"{path} already exists: bundle into a folder without it, or pass overwrite=True "
                                  "(nothing was copied)")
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
        result.save(document, overwrite=True)  # refused above unless overwrite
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


def _source_path(file: Any, array: Any) -> str:
    """The local file to copy: the path (within its confinement), or a
    `url`'s download, which must be there."""
    if isinstance(file, Url) and not file.downloaded():  # deleted since it was looked for
        raise NotDownloaded(file.url, file.size_bytes, file.host)
    return array._local_path()


def _not_bundled(error: SourceChangedError, temporaries: dict[Any, str],
                 readers: dict[Any, list[Any]]) -> SourceChangedError:
    text = str(error)
    for file, temporary in temporaries.items():
        text = text.replace(temporary, str(file))
    found = SourceChangedError(f"{text}; so nothing was bundled")
    found.block = error.block
    return found


def _copy(source: str, handle: int, temporary: str, arrays: list[Any]) -> None:
    """Copies what `arrays` read of `source` into the open temporary file:
    each array says how far into the file it reads (`_bundle_end`)."""
    kind = arrays[0].kind
    ends = [array._bundle_end() for array in arrays]
    try:
        if None in ends:  # an image, as it is
            _copy_bytes(source, handle, os.path.getsize(source))
        elif kind in ("csv", "raw"):
            _copy_bytes(source, handle, max(ends))
        elif kind == "npy":
            _copy_npy(source, handle, max(ends))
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
    """An `.npy` file of the first `rows` rows of `source` (1-D, or 2-D in C
    order), of its type."""
    fmt = np.lib.format
    with open(source, "rb") as src:
        shape, fortran, dtype = npy_header(src, source)
        offset = src.tell()
    if not shape or shape[0] < rows or (fortran and len(shape) > 1 and min(shape) > 1):
        raise SourceChangedError(f"{source} holds shape {shape}{' in Fortran order' if fortran else ''}, not the "
                                 f"{rows} rows the spec reads")
    rest = tuple(int(n) for n in shape[1:])
    header = {"descr": fmt.dtype_to_descr(dtype), "fortran_order": False, "shape": (rows, *rest)}
    out = os.fdopen(os.dup(handle), "wb")
    try:
        try:
            fmt.write_array_header_1_0(out, header)
        except ValueError:  # too long for version 1.0
            fmt.write_array_header_2_0(out, header)
        out.flush()
    finally:
        out.close()
    _copy_bytes(source, handle, rows * int(np.prod(rest, dtype=np.int64)) * dtype.itemsize, offset)


def _copy_hdf5(source: str, temporary: str, arrays: list[Any]) -> None:
    """An HDF5 file of the datasets `arrays` read, each its first rows to
    the furthest extent's end (an image's, all of it), under the same
    names; nothing else."""
    h5py = _h5py()
    ends: dict[str, int] = {}
    for array in arrays:
        ends[array.dataset] = max(ends.get(array.dataset, 0), array._bundle_end())
    with open_hdf5(source) as src, h5py.File(temporary, "w") as out:
        for name, end in ends.items():
            dataset = src.get(name)
            if not isinstance(dataset, h5py.Dataset) or dataset.ndim == 0 or dataset.shape[0] < end:
                raise SourceChangedError(f"{source} has no dataset {name} of at least {end} rows")
            copy = out.create_dataset(name, shape=(end, *dataset.shape[1:]), dtype=dataset.dtype)
            row_bytes = dataset.dtype.itemsize * int(np.prod(dataset.shape[1:], dtype=np.int64))
            step = max(1, min(BLOCK_ROWS, _CHUNK // max(1, row_bytes)))  # a wide image a few rows at a time
            for start in range(0, end, step):
                copy[start:min(start + step, end)] = dataset[start:min(start + step, end)]
        out.flush()
    with open(temporary, "rb+") as synced:
        os.fsync(synced.fileno())
