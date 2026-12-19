"""`spec.after(previous)`: the rows of a spec past an earlier one, by
position (doc/seriessource.md, section 10).

`previous` must be a prefix of `spec`: the same parts, its last perhaps a
prefix of `spec`'s, with every full block both hold hashed the same (compared
without reading) and `previous`'s last, short block still as it was (read,
one block). The result reads on its own as the new rows read within `spec`:
the same times and positions.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import Any

from .arrays import BLOCK_ROWS, ArraySpec, BlockCheck, selection_key
from .csvarrays import CsvCheck, Csv
from .errors import Error, RowsLostError, SourceRewrittenError, SpecError
from .growing import _pread
from .ranges import Range
from .recordings import Part, RecordingSpec, Table


def _require_checked(spec: RecordingSpec, what: str) -> None:
    for table in spec.tables:
        for number, part in enumerate(table.parts):
            for kind, name, array in part.all_arrays():
                if array.check is None or not array._has_extent():
                    raise SpecError(f"after() compares block checks: {what}'s table {table.name!r}, part {number}, "
                                    f"{kind}[{name!r}] has none; use spec.checked()")
    for image in spec.images:
        for key, array in image.arrays():
            if array.check is None:
                raise SpecError(f"after() compares block checks: {what}'s image {image.name!r}, {key} has none; use "
                                "spec.checked()")


def _same_images(spec: RecordingSpec, previous: RecordingSpec) -> None:
    """An image never grows, so after() keeps each as it was, and raises
    for one that is new, gone or changed (section 18.2)."""
    old = {image.name: image for image in previous.images}
    for image in spec.images:
        if image.name not in old:
            raise SourceRewrittenError(f"image {image.name!r} is new since previous: an image never grows, so "
                                       "after() gives no part of one")
        if old.pop(image.name).identity_json() != image.identity_json():
            raise SourceRewrittenError(f"image {image.name!r} is not what it was in previous: an image never grows, "
                                       "so after() gives no part of one")
    if old:
        raise SourceRewrittenError(f"image {sorted(old)[0]!r} of previous is gone")


def _ranges(part: Part) -> dict[str, Range]:
    return {name: array for name, array in part.arrays.items() if isinstance(array, Range)}


def _same_part(a: Part, b: Part) -> bool:
    if _ranges(a) != _ranges(b):
        return False
    pairs = list(a.all_arrays()), list(b.all_arrays())
    if [(k, n) for k, n, _ in pairs[0]] != [(k, n) for k, n, _ in pairs[1]]:
        return False
    return all(selection_key(x) == selection_key(y) and x._extent_json() == y._extent_json() and x.check == y.check
               for (_, _, x), (_, _, y) in zip(*pairs))


def _extends(old: ArraySpec, new: ArraySpec, where: str, verified: set[Any]) -> None:
    """`new` holds `old`'s rows and maybe more: the same selection and
    extent start, full blocks hashed the same, and `old`'s last short block
    still as it was in the file. `verified`: the short CSV blocks already
    re-read, so the columns of one file read it once."""
    if selection_key(old) != selection_key(new):
        raise SourceRewrittenError(f"{where} reads another file or selection than before")
    if isinstance(old, Csv):
        same = (old.check.first_block, old.check.first_start, old.check.header, old.byte_range[0]) == \
            (new.check.first_block, new.check.first_start, new.check.header, new.byte_range[0])
        if not same or old.byte_range[1] > new.byte_range[1]:
            raise SourceRewrittenError(f"{where}: its file's header or first rows are not what they were")
    elif old.rows[0] != new.rows[0] or old.rows[1] > new.rows[1] or old.check.first_block != new.check.first_block \
            or old.check.dtype != new.check.dtype:
        raise SourceRewrittenError(f"{where}: its rows are not where they were")
    for index, block in enumerate(old.check.blocks):
        full = block.rows == BLOCK_ROWS
        if full and (index >= len(new.check.blocks) or new.check.blocks[index] != block):
            raise SourceRewrittenError(f"{where}: block {old.check.first_block + index} is not what it was")
    blocks = old.check.blocks
    if not blocks or blocks[-1].rows == BLOCK_ROWS:
        return
    # The last, short block may have grown: re-read the rows previous had of
    # it, verified against previous's own check.
    if isinstance(old, Csv):
        # Its bytes, hashed: once for every column of the file.
        start, end, block = old.check.bounds(old.check.first_block + len(blocks) - 1)
        key = (str(old.file), start, end, block.sha256)
        if key not in verified:
            try:
                data = _pread(old._local_path(), start, end)
            except Error as error:
                raise SourceRewrittenError(f"{where}: the rows read before have changed ({error})") from None
            if hashlib.sha256(data).hexdigest() != block.sha256:
                raise SourceRewrittenError(f"{where}: the rows read before (bytes {start} to {end}) have changed")
            verified.add(key)
        return
    # Reading any row of a block verifies the whole block.
    try:
        with old.open() as reader:
            if reader.length:
                read = getattr(reader, "read_range", None) or reader.read_strings
                read(reader.length - 1, reader.length)
    except Error as error:
        raise SourceRewrittenError(f"{where}: the rows read before have changed ({error})") from None


def _rest(array: ArraySpec, rows_before: int, byte_after: int | None) -> ArraySpec:
    """`array` from row `rows_before` of its extent on, its check trimmed to
    the blocks those rows are in."""
    if isinstance(array, Csv):
        check = array.check
        start = byte_after
        keep = 0
        while keep < len(check.blocks) and check.blocks[keep].end <= start:
            keep += 1
        if keep == len(check.blocks):
            return replace(array, byte_range=(start, start), check=CsvCheck(
                check.first_block + keep, start, check.header, ()))
        first_start = check.first_start if keep == 0 else check.blocks[keep - 1].end
        return replace(array, byte_range=(start, array.byte_range[1]),
                       check=CsvCheck(check.first_block + keep, first_start, check.header, check.blocks[keep:]))
    start = array.rows[0] + rows_before
    check = array.check
    drop = start // BLOCK_ROWS - check.first_block
    blocks = () if start == array.rows[1] else check.blocks[drop:]
    return replace(array, rows=(start, array.rows[1]),
                   check=BlockCheck(check.dtype, start // BLOCK_ROWS, blocks))


def _files(part: Part) -> list[str]:
    return [str(spec.file) for _, _, spec in part.all_arrays()]


def after(spec: RecordingSpec, previous: RecordingSpec) -> RecordingSpec:
    """The rows of `spec` past `previous` (section 10); its images, which
    never grow, kept as they are."""
    if not isinstance(previous, RecordingSpec):
        raise SpecError("after() takes the RecordingSpec read before")
    _require_checked(spec, "the spec")
    _require_checked(previous, "previous")
    _same_images(spec, previous)
    from .reading import Recording

    tables: list[Table] = []
    checks: list[tuple[str, int, int]] = []  # (table, part, row) where an increment begins: order checked
    with Recording(previous) as old_reading:
        for table in spec.tables:
            try:
                old = previous.table(table.name)
            except KeyError:
                raise SpecError(f"previous has no table {table.name!r}") from None
            # Columns as dataSha256 sees them: a label or unit may change.
            if old.identity_json() != table.identity_json():
                raise SpecError(f"table {table.name!r} has other columns, x or gapOver than in previous")
            reader = old_reading.table(table.name)
            counts = [reader.count(n) for n in range(len(old.parts))]
            position = (old.first_position or 0) + sum(counts)
            # Parts of previous wholly before spec's firstPosition were dropped
            # (drop: "oldest"); the rest must be a prefix of spec (section 10).
            begins, reached, dropped = table.first_position or 0, old.first_position or 0, 0
            while dropped < len(old.parts) and reached < begins:
                reached += counts[dropped]
                dropped += 1
            # A dropped file of no rows ends where the next begins: it was
            # dropped if spec's first part is another file.
            first = _files(table.parts[0]) if table.parts else None
            while dropped < len(old.parts) and counts[dropped] == 0 and reached == begins and \
                    _files(old.parts[dropped]) != first:
                dropped += 1
            if reached != begins:
                raise SourceRewrittenError(f"table {table.name!r} begins at position {begins}, which is not where a "
                                           "part read before begins")
            if dropped and dropped == len(old.parts):
                # previous's last file is gone: rows written to it after it was
                # read may have gone too, and the order of times cannot be
                # checked across it.
                raise RowsLostError(f"table {table.name!r}: every part read before was dropped, the last one too: "
                                    "rows written after it was read may have been lost")
            olds, counts = old.parts[dropped:], counts[dropped:]
            if len(olds) > len(table.parts):
                raise SourceRewrittenError(f"table {table.name!r} has fewer parts than before")
            parts: list[Part] = []
            if olds:
                last = len(olds) - 1
                for number in range(last):
                    if not _same_part(olds[number], table.parts[number]):
                        raise SourceRewrittenError(f"table {table.name!r}, part {number} is not what it was")
                old_part, new_part = olds[last], table.parts[last]
                where = f"table {table.name!r}, part {last}"
                if _ranges(old_part) != _ranges(new_part) or \
                        [(k, n) for k, n, _ in old_part.all_arrays()] != [(k, n) for k, n, _ in new_part.all_arrays()]:
                    raise SourceRewrittenError(f"{where} is not where it was")
                verified: set[Any] = set()
                for (kind, name, a), (_, _, b) in zip(old_part.all_arrays(), new_part.all_arrays()):
                    _extends(a, b, f"{where}, {kind}[{name!r}]", verified)
                before = counts[last]
                arrays = {}
                for kind, name, array in new_part.all_arrays():
                    old_array = getattr(old_part, kind)[name]
                    byte_after = old_array.byte_range[1] if isinstance(old_array, Csv) else None
                    arrays[(kind, name)] = _rest(array, before, byte_after)
                # A range goes on from the rows read: the same places, from row `before`.
                for name, array in _ranges(new_part).items():
                    arrays[("arrays", name)] = replace(array, start_row=array.start_row + before)
                rest = replace(new_part, arrays={n: arrays[("arrays", n)] for n in new_part.arrays},
                               status={n: arrays[("status", n)] for n in new_part.status} if new_part.status else None,
                               row_count=None if new_part.row_count is None else new_part.row_count - before)
                if rest.known_count() != 0:
                    parts.append(rest)
                    checks.append((table.name, last, before))
                elif len(table.parts) > len(olds):
                    checks.append((table.name, last + 1, 0))
            parts.extend(table.parts[len(olds):])
            tables.append(replace(table, parts=parts, first_position=position))
    _check_order(spec, checks)
    return replace(spec, tables=tables)


def _check_order(spec: RecordingSpec, checks: list[tuple[str, int, int]]) -> None:
    """The first new row's x, checked against the row before it (section
    7.2): reading it within `spec` compares it with the row before. A
    range's places are its spec's, and were checked when it was made."""
    from .reading import Recording

    with Recording(spec) as reading:
        for name, number, row in checks:
            table = spec.table(name)
            if table.x is None:
                continue
            reader = reading.table(name)
            while number < len(table.parts) and reader.count(number) <= row:
                number, row = number + 1, 0
            if number < len(table.parts):
                reader._source(number, "arrays", table.x).read_range(row, row + 1)


__all__ = ["after"]
