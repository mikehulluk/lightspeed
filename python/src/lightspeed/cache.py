"""Pyramid files in the cache folder (doc/cache-format.md, schema 4).

A pyramid is named `<key>.h5`, `key` a hash of what the series is (its
arrays' seriessource identities and how it is reduced), worked out without
opening a file: so finding one is computing its key and opening the file.
Building takes a lock named by the key, so two processes do not build one
pyramid twice. The folder is capped (`cache_limit`): when a build finishes,
the pyramids opened least recently are removed until it fits.
"""

from __future__ import annotations

import datetime
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import h5py
import numpy as np

from .cachedir import cache_lock
from .constants import DEFAULT_CACHE_LIMIT, MIN_LEVEL_BUCKETS, SCHEMA_VERSION, is_power_of_two
from .exceptions import CacheCorruptError, InvalidSeriesError, NonMonotonicXError
from .pyramid import LevelArrays, LevelZeroBuilder, cascade_levels
from .status import MASK_DTYPE

_limit = DEFAULT_CACHE_LIMIT


def cache_limit(limit: int | None = None) -> int:
    """The most bytes of pyramids the cache folder keeps (10 GB unless set):
    with `limit`, sets it for this process. Returns the limit."""
    global _limit
    if limit is not None:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise ValueError(f"the cache limit is a whole number of bytes, not {limit!r}")
        _limit = limit
    return _limit


@dataclass(frozen=True)
class CacheHandle:
    """An open pyramid file, and what a query needs to know of it."""

    path: Path
    key: str
    source_length: int
    chunk_size: int
    irregular_x: bool
    n_levels: int
    dtype: np.dtype
    x_dtype: np.dtype | None
    _h5: h5py.File = field(repr=False, compare=False)
    # Small arrays read from the file once (see query.level0_x_bounds); the
    # handle is frozen but the dict is not.
    _memo: dict = field(default_factory=dict, repr=False, compare=False)

    def level_group(self, level: int) -> h5py.Group:
        return self._h5[f"/levels/{level}"]

    def close(self) -> None:
        self._h5.close()


def open_cache(cache_dir: Path, key: str) -> CacheHandle | None:
    """The pyramid named `key`, or None if there is none, or it is not sound.
    Opening it counts as using it, for the cache cap."""
    path = Path(cache_dir) / f"{key}.h5"
    try:
        handle = _open(path, key)
    except (OSError, CacheCorruptError):
        return None
    try:
        os.utime(path)  # the least recently opened are removed first
    except OSError:
        pass
    return handle


def _open(path: Path, key: str) -> CacheHandle:
    handle_file = h5py.File(path, "r")
    try:
        attrs = handle_file.attrs
        if int(attrs.get("schema_version", -1)) != SCHEMA_VERSION:
            raise CacheCorruptError(f"{path} has an unsupported schema_version")
        if attrs.get("key") != key:
            raise CacheCorruptError(f"{path}'s key attribute does not match its name")
        irregular_x = bool(attrs["irregular_x"])
        n_levels = int(attrs["n_levels"])
        wanted = ("y_min", "y_max", "missing") + (("x_min", "x_max") if irregular_x else ())
        for level in range(n_levels):
            for name in wanted:
                if f"/levels/{level}/{name}" not in handle_file:
                    raise CacheCorruptError(f"{path} is missing level {level}'s {name}")
        return CacheHandle(
            path=path,
            key=key,
            source_length=int(attrs["source_length"]),
            chunk_size=int(attrs["chunk_size"]),
            irregular_x=irregular_x,
            n_levels=n_levels,
            dtype=np.dtype(attrs["dtype"]),
            x_dtype=np.dtype(attrs["x_dtype"]) if irregular_x else None,
            _h5=handle_file,
        )
    except BaseException:
        handle_file.close()
        raise


# What a build reads: for each block of rows in order, (values as float64,
# NaN where not valid; coordinates or None; missing-kind bits).
Blocks = Callable[[], Iterator[tuple[np.ndarray, np.ndarray | None, np.ndarray]]]


def get_or_build(
    cache_dir: Path,
    key: str,
    blocks: Blocks,
    *,
    length: int,
    chunk_size: int,
    dtype: np.dtype,
    x_dtype: np.dtype | None,
    hints: tuple[str, str] = ("", ""),
    progress: Callable[[int], None] | None = None,
) -> CacheHandle:
    """The pyramid named `key`, built from `blocks` if it is not there.

    The build holds the lock `locks/build-<key[:16]>.lock`, and looks again
    once it has it: another process may have just built it. `progress(rows)`
    is told the rows of each block as it is reduced. `hints` (the source's
    path, and what of it) are written for people, never read.
    """
    if not is_power_of_two(chunk_size):
        raise InvalidSeriesError(f"chunk_size must be a power of two, got {chunk_size}")
    with cache_lock(cache_dir, f"build-{key[:16]}"):
        handle = open_cache(cache_dir, key)
        if handle is not None:
            return handle
        irregular = x_dtype is not None
        builder = LevelZeroBuilder(chunk_size, irregular)
        done = 0
        last_x = None
        for values, x, bits in blocks():
            if x is not None:
                _require_non_decreasing(x, last_x, done, hints)
                if len(x):
                    last_x = x[-1]
            builder.feed(values, x, bits)
            done += len(values)
            if progress is not None:
                progress(len(values))
        if done != length:
            raise InvalidSeriesError(f"{hints[0]} gave {done} rows, not {length}")
        levels = cascade_levels(builder.finish(), MIN_LEVEL_BUCKETS)
        path = Path(cache_dir) / f"{key}.h5"
        _write(path, key=key, length=length, chunk_size=chunk_size, levels=levels, dtype=dtype, x_dtype=x_dtype,
               hints=hints)
        _keep_within_limit(Path(cache_dir), path)
        handle = open_cache(cache_dir, key)
        if handle is None:
            raise CacheCorruptError(f"{path} was written but cannot be opened")
        return handle


def _require_non_decreasing(x: np.ndarray, before: Any, offset: int, hints: tuple[str, str]) -> None:
    """NonMonotonicXError at the first coordinate less than the one before it."""
    if not len(x):
        return
    if before is not None and x[0] < before:
        bad = offset
    else:
        steps = np.flatnonzero(x[1:] < x[:-1])
        if not steps.size:
            return
        bad = offset + int(steps[0]) + 1
    raise NonMonotonicXError(f"{hints[0]} {hints[1]}: row {bad}'s x is less than the row before it's; "
                             "lightspeed draws x that does not decrease")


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
            attrs["n_levels"] = len(levels)
            attrs["source_path_hint"] = hints[0]
            attrs["dataset_path_hint"] = hints[1]
            attrs["built_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            for number, level in enumerate(levels):
                group = handle.create_group(f"/levels/{number}")
                group.create_dataset("y_min", data=level.y_min, compression="lzf")
                group.create_dataset("y_max", data=level.y_max, compression="lzf")
                missing = level.missing if level.missing is not None else np.zeros(len(level.y_min), MASK_DTYPE)
                group.create_dataset("missing", data=missing.astype(MASK_DTYPE, copy=False), compression="lzf")
                if x_dtype is not None:
                    group.create_dataset("x_min", data=level.x_min, compression="lzf")
                    group.create_dataset("x_max", data=level.x_max, compression="lzf")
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


def _keep_within_limit(cache_dir: Path, built: Path) -> None:
    """Removes the pyramids opened least recently until the folder holds at
    most `cache_limit()` bytes of them; never `built`, the one just made."""
    found = []
    for path in cache_dir.glob("*.h5"):
        try:
            stat = path.stat()
        except OSError:
            continue
        found.append((stat.st_mtime_ns, stat.st_size, path))
    total = sum(size for _, size, _ in found)
    for _, size, path in sorted(found, key=lambda entry: entry[0]):
        if total <= _limit:
            break
        if path == built:
            continue
        try:
            path.unlink()
        except OSError:  # open elsewhere on Windows, or already removed
            continue
        total -= size
