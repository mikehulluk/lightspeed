"""Extending a checked array as its file grows (doc/seriessource.md,
section 9): the last, short block is re-read and must hash as before; only
the new bytes are read and hashed.

Starting from an empty check, the same code checks a file from scratch, so
a spec extended in any number of steps has the same blocks as one made at
once.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import replace

import numpy as np

from .arrays import BLOCK_ROWS, ArraySpec, BlockCheck, Hdf5, Npy, Raw, _os_error, raw_rows
from .csvarrays import (
    _BOM,
    _SCAN_BYTES,
    CsvBlock,
    CsvCheck,
    CsvColumn,
    _IncompleteHeader,
    _Parser,
    _record_ends,
    column_index,
    read_header,
)
from .errors import Error, SourceChangedError, SourceRewrittenError
from .hashing import type_name


class Waiting(Exception):
    """The file is not ready to be read yet: a header still being written."""


class Growth:
    """An array's rows as its file holds them now: `available` rows, of
    which `take(n)` gives a checked spec of the first n."""

    available: int

    def take(self, rows: int) -> ArraySpec:
        raise NotImplementedError


def _pread(path: str, start: int, end: int, short: bool = False) -> bytes:
    try:
        with open(path, "rb") as handle:
            handle.seek(start)
            data = handle.read(end - start)
    except OSError as error:
        raise _os_error(path, error, "read") from error
    if len(data) != end - start and not short:
        raise SourceChangedError(f"{path} ends at byte {start + len(data)}, before byte {end}")
    return data


def _header(spec: CsvColumn, path: str, final: bool, read_before: bool) -> int:
    """Where the first record of a CSV starts, its column checked; Waiting if
    its header is not complete and the file may still be being written."""
    try:
        if not final and not read_before and _Parser(spec.resolved_format()).encoding == "utf-8":
            begins = _pread(path, 0, len(_BOM), short=True)
            if len(begins) < len(_BOM) and _BOM.startswith(begins):
                raise _IncompleteHeader(f"{path} has no first line yet")  # it may still begin with a BOM
        end, names = read_header(path, spec.format)
    except _IncompleteHeader as error:
        if read_before:
            raise SourceRewrittenError(f"{error}, but it was read before: it has been rewritten") from None
        if final:
            raise SourceChangedError(f"{error}; it is read as finished, since only the last file of a template "
                                     "with updates=\"append\" may still be being written") from None
        raise Waiting(f"{path}'s header is not complete yet") from None
    if names is not None and spec.column is not None:
        column_index(path, names, spec.column)
    return end


class CsvGrowth(Growth):
    """A CSV column from `old` (checked, its extent starting at its first
    record), or from nothing, to its file's end. `final`: the file is
    finished, so a last record without its line end is a row."""

    def __init__(self, spec: CsvColumn, old: CsvColumn | None, final: bool) -> None:
        path = spec._local_path()
        self.spec, self.path = spec, path
        header_end = _header(spec, path, final, old is not None)
        try:
            size = os.stat(path).st_size  # after the header: a logger may be writing it
        except OSError as error:
            raise _os_error(path, error, "looked at") from error
        header = hashlib.sha256(_pread(path, 0, header_end)).hexdigest()
        if old is not None and old.byte_range[1] > old.byte_range[0]:
            # A last record read without its line end was read as finished:
            # its file may not change at all.
            end = old.byte_range[1]
            if size < end or (_pread(path, end - 1, end) != b"\n" and size != end):
                raise SourceRewrittenError(f"{path} has changed since it was read as finished (its last record, "
                                           "without a line end, was a row)")
        if old is None:
            old = replace(spec, byte_range=(header_end, header_end), check=CsvCheck(0, header_end, header, ()))
        check = old.check
        if check.header != header or check.first_start != header_end or old.byte_range[0] != header_end:
            raise SourceRewrittenError(f"{path}'s header is not what it was")
        keep = len(check.blocks)
        if keep and check.blocks[-1].rows < BLOCK_ROWS:
            keep -= 1
            start, end, block = check.bounds(check.first_block + keep)
            if size < end or hashlib.sha256(_pread(path, start, end)).hexdigest() != block.sha256:
                raise SourceRewrittenError(f"{path}: the rows read before (bytes {start} to {end}) are not what "
                                           "they were")
        elif size < old.byte_range[1]:
            raise SourceRewrittenError(f"{path} is {size} bytes, shorter than the {old.byte_range[1]} read before")
        self.old, self.keep = old, keep
        self.tail = check.first_start if keep == 0 else check.blocks[keep - 1].end
        # Record ends from the tail to the file's end.
        quote = _Parser(spec.resolved_format()).quote_byte
        ends, pos, odd = [], self.tail, False
        while pos < size:
            data = _pread(path, pos, min(pos + _SCAN_BYTES, size))
            found, odd = _record_ends(data, quote, odd)
            ends.extend((found + pos).tolist())
            pos += len(data)
        last = ends[-1] if ends else self.tail
        if final and last < size:
            if odd:
                raise SourceChangedError(f"{path}: a quote is not closed before the end of the file")
            ends.append(size)  # a last record without its line end: the logger has moved on
        self.ends = ends
        self.available = keep * BLOCK_ROWS + len(ends)
        before = sum(block.rows for block in check.blocks)
        if self.available < before:
            raise SourceRewrittenError(f"{path} holds {self.available} rows, fewer than the {before} read before")

    def take(self, rows: int) -> CsvColumn:
        check, keep = self.old.check, self.keep
        new = rows - keep * BLOCK_ROWS
        if new < 0:
            raise SourceRewrittenError(f"{self.path} has fewer rows than were read before")
        blocks = list(check.blocks[:keep])
        start = self.tail
        for first in range(0, new, BLOCK_ROWS):
            count = min(BLOCK_ROWS, new - first)
            end = self.ends[first + count - 1]
            blocks.append(CsvBlock(count, end, hashlib.sha256(_pread(self.path, start, end)).hexdigest()))
            start = end
        end = blocks[-1].end if blocks else check.first_start
        return replace(self.spec, byte_range=(check.first_start, end),
                       check=CsvCheck(check.first_block, check.first_start, check.header, tuple(blocks)))


class RawGrowth(Growth):
    """A raw array from `old` (checked, from row 0), or from nothing, to the
    last whole row its file holds."""

    def __init__(self, spec: Raw, old: Raw | None) -> None:
        path = spec._local_path()
        self.spec, self.path = spec, path
        try:
            size = os.stat(path).st_size
        except OSError as error:
            raise _os_error(path, error, "looked at") from error
        self.available = _raw_rows(spec, size)
        if old is None:
            old = replace(spec, rows=(0, 0), check=BlockCheck(type_name(np.dtype(spec.dtype)), 0, ()))
        if old.rows[0] != 0 or self.available < old.rows[1]:
            raise SourceRewrittenError(f"{path} holds {self.available} rows, fewer than the {old.rows[1]} read before")
        blocks = old.check.blocks
        self.keep = len(blocks) - (1 if blocks and blocks[-1].rows < BLOCK_ROWS else 0)
        if self.keep < len(blocks):  # the last, short block: read, so verified
            try:
                with old.open() as reader:
                    reader.read_range(reader.length - 1, reader.length)
            except Error as error:
                raise SourceRewrittenError(f"{path}: the rows read before are not what they were ({error})") from None
        self.old = old

    def take(self, rows: int) -> Raw:
        start = self.keep * BLOCK_ROWS
        blocks = list(self.old.check.blocks[:self.keep])
        if rows > start:
            tail = replace(self.spec, rows=(start, rows), check=None).checked()
            blocks.extend(tail.check.blocks)
        return replace(self.spec, rows=(0, rows), check=BlockCheck(self.old.check.dtype, 0, tuple(blocks)))


class FixedGrowth(Growth):
    """An HDF5 or .npy array, which does not grow: checked once, then the
    same every scan."""

    def __init__(self, spec: Hdf5 | Npy, old: Hdf5 | Npy | None) -> None:
        unchecked = replace(spec, rows=None, check=None)
        with unchecked.open() as reader:
            length = reader.length
        if old is None:
            old = spec.checked()
        elif length != old.rows[1]:
            raise SourceRewrittenError(f"{spec.file} has {length} rows, not the {old.rows[1]} read before: an HDF5 "
                                       "or .npy file may not grow")
        self.old, self.available = old, length

    def take(self, rows: int) -> ArraySpec:
        if rows != self.available:
            raise SourceChangedError(f"{self.old.file} has {self.available} rows; the part's other arrays have "
                                     f"{rows}. An HDF5 or .npy file does not grow, so it is written whole, once its "
                                     "part's other files are")
        return self.old


def growth(spec: ArraySpec, old: ArraySpec | None, final: bool) -> Growth:
    if isinstance(spec, CsvColumn):
        return CsvGrowth(spec, old, final)
    if isinstance(spec, Raw):
        return RawGrowth(spec, old)
    return FixedGrowth(spec, old)


def ends_at_extent(spec: ArraySpec) -> bool:
    """Whether a checked array's file ends where its extent does: a finished
    file that has not grown (a CSV or raw file by its size, a .npy file by
    its header, an HDF5 dataset by its length)."""
    if isinstance(spec, (Hdf5, Npy)):
        with replace(spec, rows=None, check=None).open() as reader:
            return reader.length == spec.rows[1]
    path = spec._local_path()
    try:
        size = os.stat(path).st_size
    except OSError as error:
        raise _os_error(path, error, "looked at") from error
    if isinstance(spec, CsvColumn):
        return size == spec.byte_range[1]
    return _raw_rows(spec, size) == spec.rows[1]


def _raw_rows(spec: Raw, size: int) -> int:
    itemsize = np.dtype(spec.dtype).itemsize
    return raw_rows(size, spec.offset or 0, itemsize, spec.stride or itemsize)
