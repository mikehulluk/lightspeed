"""Pyramid files in the cache folder (doc/cache-format.md, schema 5).

A pyramid is named `<key>.h5`, `key` a hash of what the series is (its
arrays' seriessource identities and how it is reduced), worked out without
opening a file: so finding one is computing its key and opening the file.
Building takes a lock named by the key, so two processes do not build one
pyramid twice. The folder is capped (`cache_limit`): once a view has built
what it needs, the pyramids opened least recently are removed until it fits.
"""

from __future__ import annotations

import datetime
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np
import seriessource as ss

from .constants import DEFAULT_CACHE_LIMIT, SCHEMA_VERSION
from .exceptions import CacheCorruptError
from .pyramid import _IN_MEMORY_BUCKETS, _NAMES, BUCKET_DTYPE, LevelArrays, Pyramid, Rows, _OnDisk, build_levels, x_dtype_of

_limit = DEFAULT_CACHE_LIMIT


def cache_limit(limit: int | str | None = None) -> int:
    """The most bytes of pyramids the cache folder keeps (10 GB unless set):
    with `limit`, sets it for this process, as a whole number of bytes or a
    size such as "100 GB" (`seriessource.parse_size`). Returns the limit."""
    global _limit
    if limit is not None:
        if isinstance(limit, str):
            limit = ss.parse_size(limit)
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise ValueError(f"the cache limit is a whole number of bytes, or a size such as '100 GB', not {limit!r}")
        _limit = limit
    return _limit


def open_pyramid(cache_folder: Path, key: str) -> Pyramid | None:
    """The pyramid named `key`, or None if there is none, or its file is not
    a sound one; any other error (no permission, too many open files)
    raises. Opening it counts as using it, for the cache cap."""
    path = Path(cache_folder) / f"{key}.h5"
    try:
        pyramid = _read(path, key)
    except FileNotFoundError:
        return None
    except OSError as error:
        if error.errno is not None:
            raise  # the system's, not the file's
        return None  # h5py's own: not an HDF5 file it can read
    except CacheCorruptError:
        return None
    try:
        os.utime(path)  # the least recently opened are removed first
    except OSError:
        pass  # a cache folder we may not write: the cap is another's to keep
    return pyramid


def _read(path: Path, key: str) -> Pyramid:
    """The pyramid in `path`, its small levels read into memory (one read,
    or two with x); the file is closed again. A level too large is left
    there, but for level 0's x, which every zoom searches."""
    with h5py.File(path, "r") as file:
        try:
            attrs = file.attrs
            if int(attrs.get("schema_version", -1)) != SCHEMA_VERSION:
                raise CacheCorruptError(f"{path} has an unsupported schema_version")
            if attrs.get("key") != key:
                raise CacheCorruptError(f"{path}'s key attribute does not match its name")
            starts = np.asarray(attrs["level_starts"], dtype=np.int64)
            counts = np.diff(starts)
            small = int(np.argmax(counts <= _IN_MEMORY_BUCKETS)) if (counts <= _IN_MEMORY_BUCKETS).any() else len(counts)
            buckets = file["/buckets"][starts[small]:]
            irregular = bool(attrs["irregular_x"])
            if irregular:
                x = file["/x"][starts[small]:]
                x0 = x[:counts[0]] if small == 0 else file["/x"][:counts[0]]
            levels = []
            for number, count in enumerate(counts):
                if number < small:
                    level = {name: _OnDisk(int(count)) for name in _NAMES[:3]}
                    if irregular:
                        level.update({name: (x0[name] if number == 0 else _OnDisk(int(count)))
                                      for name in _NAMES[3:]})
                else:
                    rows = slice(starts[number] - starts[small], starts[number + 1] - starts[small])
                    level = {name: buckets[name][rows] for name in _NAMES[:3]}
                    if irregular:
                        level.update({name: x[name][rows] for name in _NAMES[3:]})
                levels.append(level)
            if len(buckets) != starts[-1] - starts[small] or (irregular and len(x) != len(buckets)):
                raise CacheCorruptError(f"{path} holds fewer buckets than its levels")
            return Pyramid(levels, int(attrs["source_length"]), int(attrs["chunk_size"]), path)
        except (KeyError, ValueError) as error:
            raise CacheCorruptError(f"{path} is not a whole pyramid: {error}") from error


def get_or_build(cache_folder: Path, key: str, read: Rows, *, length: int, chunk_size: int, dtype: np.dtype,
                 x_dtype: np.dtype | None, hints: tuple[str, str] = ("", ""),
                 progress: Callable[[int], None] | None = None) -> Pyramid:
    """The pyramid named `key`, built from `read` if it is not there.

    The build holds the lock `locks/build-<key[:16]>.lock`, and looks again
    once it has it: another process may have just built it. `hints` (the
    source's path, and what of it) are written for people, never read.
    """
    with _lock(Path(cache_folder), f"build-{key[:16]}"):
        pyramid = open_pyramid(cache_folder, key)
        if pyramid is not None:
            return pyramid
        levels = build_levels(read, length, chunk_size, irregular=x_dtype is not None, where=" ".join(hints),
                              progress=progress)
        path = Path(cache_folder) / f"{key}.h5"
        _write(path, key=key, length=length, chunk_size=chunk_size, levels=levels, dtype=dtype, x_dtype=x_dtype,
               hints=hints)
        return Pyramid.of(levels, length, chunk_size, path)


def _write(path: Path, *, key: str, length: int, chunk_size: int, levels: list[LevelArrays], dtype: np.dtype,
           x_dtype: np.dtype | None, hints: tuple[str, str]) -> None:
    """Writes the file whole to a temporary name, then renames it into place."""
    fd, tmp_name = tempfile.mkstemp(prefix="cache-", suffix=".h5.tmp", dir=path.parent)
    os.close(fd)
    try:
        with h5py.File(tmp_name, "w") as handle:
            attrs = handle.attrs
            attrs["schema_version"] = SCHEMA_VERSION
            attrs["key"] = key
            attrs["source_length"] = length
            attrs["chunk_size"] = chunk_size
            attrs["irregular_x"] = np.uint8(x_dtype is not None)
            attrs["dtype"] = str(np.dtype(dtype))
            if x_dtype is not None:
                attrs["x_dtype"] = str(np.dtype(x_dtype))
            attrs["level_starts"] = np.cumsum([0] + [len(level.y_min) for level in levels]).astype(np.int64)
            attrs["source_path_hint"] = hints[0]
            attrs["dataset_path_hint"] = hints[1]
            attrs["built_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            buckets = np.empty(sum(len(level.y_min) for level in levels), BUCKET_DTYPE)
            for name in _NAMES[:3]:
                buckets[name] = np.concatenate([getattr(level, name) for level in levels])
            handle.create_dataset("/buckets", data=buckets, compression="lzf")
            if x_dtype is not None:
                x = np.empty(len(buckets), x_dtype_of(x_dtype))
                for name in _NAMES[3:]:
                    x[name] = np.concatenate([getattr(level, name) for level in levels])
                handle.create_dataset("/x", data=x, compression="lzf")
        try:
            os.replace(tmp_name, path)
        except PermissionError:
            # Windows refuses to replace a file another process has open.
            # The file there has the same key, so it holds the same pyramid.
            if not path.is_file():
                raise
            os.remove(tmp_name)
    except BaseException:
        try:
            os.remove(tmp_name)
        except OSError:
            pass
        raise


def keep_within_limit(cache_folder: Path, keep: set[Path]) -> None:
    """Removes the pyramids opened least recently until the folder holds at
    most `cache_limit()` bytes of them; never those in `keep`, which a view
    has just opened or built."""
    found = []
    for path in Path(cache_folder).glob("*.h5"):
        try:
            stat = path.stat()
        except OSError:
            continue
        found.append((stat.st_mtime_ns, stat.st_size, path))
    total = sum(size for _, size, _ in found)
    for _, size, path in sorted(found, key=lambda entry: entry[0]):
        if total <= _limit:
            break
        if path in keep:
            continue
        try:
            path.unlink()
        except OSError:  # open elsewhere on Windows, or already removed
            continue
        total -= size


def _lock(cache_folder: Path, name: str) -> Any:
    """A lock other processes honour (filelock's: `flock`, or `msvcrt` on
    Windows), for one thing in the cache folder: `locks/<name>.lock`."""
    from filelock import FileLock

    locks = cache_folder / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    return FileLock(locks / f"{name}.lock")
