"""Level 3: `RecordingSpecTemplate`, a rule that makes a recording from files
that come and go (doc/seriessource.md, sections 8, 9 and 11).

`scan()` fills the template's part in for every matched file and gives an
ordinary, checked `RecordingSpec`; `scan(since=)` extends an earlier one,
reading one block and the new bytes; `follow(state=)` keeps how far an
output has got.
"""

from __future__ import annotations

import os
import re
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import Any, Iterable, Mapping

from .arrays import _os_error, selection_key
from .jsontext import _all_safe, _expect_object, _optional, _required
from .canonical import digest
from .csvarrays import Csv
from .jsontext import read_json
from .errors import (
    FollowerConflictError,
    RowsLostError,
    SourceChangedError,
    SourceMissingError,
    SourceRewrittenError,
    SpecError,
)
from .files import (FILE, FilePattern, Path, check_relative, refuse_existing, require_extension,
                    write_json_atomic)
from .growing import Growth, Waiting, ends_at_extent, growth
from .recordings import (
    VERSION,
    Column,
    Part,
    RecordingSpec,
    StatusCode,
    Table,
    _groups,
    _part_from_json,
    _part_to_json,
    check_id,
)
from .ranges import Range

UPDATES = ("none", "append", "replace")


# --- the glob (section 8) ----------------------------------------------------------

_WILD = re.compile(r"[*?]")


def _segment_regex(segment: str) -> re.Pattern[str]:
    return re.compile("".join(".*" if c == "*" else "." if c == "?" else re.escape(c) for c in segment), re.S)


def _order(relative: str) -> list[list[tuple[int, Any]]]:
    """Path segments as runs of ASCII digits (by value, first) and of text."""
    return [[(0, int(run)) if run[0] in "0123456789" else (1, run) for run in re.findall(r"[0-9]+|[^0-9]+", seg)]
            for seg in relative.split("/")]


@dataclass(frozen=True)
class Glob:
    """Files matching a pattern: `*` and `?` within a name, `**` for any
    number of folders; names starting with `.` never matched by a wildcard.
    Matched in number order: `run-9` before `run-10`."""

    pattern: str

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, (str, os.PathLike)):
            raise SpecError("a glob is a pattern of paths, such as \"logs/run-*.csv\"")
        text = os.fspath(self.pattern)
        text = text if os.path.isabs(text) else os.path.abspath(text)
        segments = text.split("/")
        for segment in segments:
            if "**" in segment and segment != "**":
                raise SpecError(f"in a glob, ** is a whole segment (\"logs/**/run.csv\"), not {segment!r}")
        if segments[-1] in ("", "**"):
            raise SpecError(f"a glob ends with a file name: {text!r}")
        object.__setattr__(self, "pattern", text)

    def _prefix(self) -> tuple[str, list[str]]:
        segments = self.pattern.split("/")
        fixed = 0
        while fixed < len(segments) - 1 and not _WILD.search(segments[fixed]) and segments[fixed] != "**":
            fixed += 1
        return "/".join(segments[:fixed]) or "/", segments[fixed:]

    def match(self) -> list[str]:
        """The matching files, in order; SourceMissingError if none."""
        root, rest = self._prefix()
        found = sorted(set(_walk(root, rest)), key=lambda p: (_order(os.path.relpath(p, root)), p))
        if not found:
            raise SourceMissingError(f"no file matches {self.pattern}")
        seen: dict[tuple[int, int], str] = {}
        for path in found:
            try:
                stat = os.stat(path)
            except OSError as error:  # gone since the walk found it
                raise _os_error(path, error, "looked at") from error
            key = (stat.st_dev, stat.st_ino)
            if key in seen:
                raise SpecError(f"{self.pattern} matches one file twice, as {seen[key]} and {path} (through a link): "
                                "its rows would be read twice")
            seen[key] = path
        return found

    def to_json(self, base: Any = None) -> dict[str, str]:
        pattern = self.pattern
        if base is not None:
            pattern = os.path.relpath(pattern, os.path.abspath(os.fspath(base)))
        return {"kind": "glob", "glob": pattern.replace(os.sep, "/")}


def _walk(folder: str, segments: list[str]) -> list[str]:
    if not segments:
        return [folder] if os.path.isfile(folder) else []
    segment, rest = segments[0], segments[1:]
    try:
        names = os.listdir(folder) if os.path.isdir(folder) else []
    except OSError:
        names = []
    if segment == "**":
        out = _walk(folder, rest)
        for name in names:
            path = os.path.join(folder, name)
            if not name.startswith(".") and os.path.isdir(path) and not os.path.islink(path):
                out += _walk(path, segments)
        return out
    if not _WILD.search(segment):
        path = os.path.join(folder, segment)
        return _walk(path, rest) if os.path.lexists(path) else []
    regex = _segment_regex(segment)
    out = []
    for name in names:
        if not name.startswith(".") and regex.fullmatch(name):
            out += _walk(os.path.join(folder, name), rest)
    return out


# --- tables and templates ------------------------------------------------------------


@dataclass(frozen=True)
class TableTemplate:
    """A template's table: its columns, x and gapOver as a table's, and one
    part written with file patterns (`ss.FILE`, `ss.FilePattern(...)`),
    filled in for each matched file; or, in a template with
    `parts_from_files`, no part: each file's own spec gives it. A range x in
    the part is placed by the scan: each file's rows go on from the file
    before's."""

    name: str
    _: KW_ONLY
    columns: Iterable[Column]
    part: Part | None = None
    x: str | None = None
    gap_over: Any = None

    def __post_init__(self) -> None:
        if self.part is None:
            table = self._table()
            object.__setattr__(self, "columns", table.columns)
            object.__setattr__(self, "gap_over", table.gap_over)
            return
        if not isinstance(self.part, Part):
            raise SpecError(f"table template {self.name!r}: part is an ss.Part")
        # The table's own rules (columns, x, the part's arrays).
        table = Table(self.name, columns=self.columns, parts=[self.part], x=self.x, gap_over=self.gap_over)
        object.__setattr__(self, "columns", table.columns)
        object.__setattr__(self, "gap_over", table.gap_over)
        where = f"table template {self.name!r}"
        part = self.part
        if part.row_count is not None:
            raise SpecError(f"{where}: its part has no rowCount: scan gives it")
        for name, array in part.arrays.items():
            if isinstance(array, Range) and array.start_row:
                raise SpecError(f"{where}: its part's range has no startRow: scan gives it, each file's rows going "
                                "on from the file before's")
        for kind, key, spec in part.all_arrays():
            if not isinstance(spec.file, FilePattern):
                raise SpecError(f"{where}, {kind}[{key!r}]: a template's arrays name files by patterns (ss.FILE, "
                                "ss.FilePattern(\"{dir}/{stem}.status.csv\")), filled in for each matched file")
            if spec.check is not None or spec._has_extent():
                raise SpecError(f"{where}, {kind}[{key!r}]: a template's arrays have no check or extent: scan "
                                "gives them")
        if not any(spec.file == FILE for _, _, spec in part.all_arrays()):
            raise SpecError(f"{where}: one of its part's arrays is the matched file itself (ss.FILE), so each part "
                            "can be told by its file")

    def _table(self, parts: Iterable[Part] = (), first_position: int | None = None) -> Table:
        return Table(self.name, columns=self.columns, parts=parts, x=self.x, gap_over=self.gap_over, first_position=first_position)

    def fill(self, matched: str) -> Part:
        """The part for one matched file, unchecked (a range as written)."""
        def filled(spec: Any) -> Any:
            return spec if isinstance(spec, Range) else replace(spec, file=spec.file.fill(matched))
        part = self.part
        return Part({k: filled(v) for k, v in part.arrays.items()},
                    status={k: filled(v) for k, v in part.status.items()} if part.status else None)

    def file_of(self, part: Part) -> str:
        """The matched file a scanned part was made for."""
        for kind, key, spec in self.part.all_arrays():
            if spec.file == FILE:
                file = getattr(part, kind).get(key) if getattr(part, kind) else None
                if file is None or not isinstance(file.file, Path):
                    raise SpecError(f"since was not scanned from this template: table {self.name!r}'s {kind}[{key!r}] "
                                    f"is the matched file, but since names {file.file if file else 'none'}")
                return file.file.path
        raise AssertionError

    def to_json(self, base: Any = None) -> dict[str, Any]:
        obj = self._table().to_json()
        del obj["parts"]
        if self.part is not None:
            obj["part"] = _part_to_json(self._table(), self.part, base)
        return obj


@dataclass(frozen=True)
class RecordingSpecTemplate:
    """A rule that makes a `RecordingSpec` from the files a glob matches
    (section 8)."""

    id: str
    _: KW_ONLY
    files: Glob
    tables: Iterable[TableTemplate]
    updates: str | None = None  # none (default), append, replace
    drop: str | None = None  # oldest
    title: str | None = None
    provenance: Mapping[str, Any] | None = None
    status_codes: Iterable[StatusCode] | None = None
    parts_from_files: bool = False  # each matched file holds its own spec, which gives its parts
    # How the template was loaded (ss.load confine=): each file's own spec is
    # loaded so too. Not saved, not compared.
    _confine: Any = field(default=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        check_id(self.id, "a template")
        if not isinstance(self.files, Glob):
            object.__setattr__(self, "files", Glob(self.files))
        tables = tuple(self.tables)
        if not tables or not all(isinstance(t, TableTemplate) for t in tables):
            raise SpecError("a template has at least one table, each an ss.TableTemplate")
        object.__setattr__(self, "tables", tables)
        if not isinstance(self.parts_from_files, bool):
            raise SpecError("parts_from_files is True or False")
        for table in tables:
            if (table.part is None) != self.parts_from_files:
                raise SpecError(f"table {table.name!r}: " + (
                    "a template with parts_from_files takes each file's parts from the spec it holds, so its tables "
                    "have no part" if self.parts_from_files else
                    "a template's tables each have a part, written with file patterns (or the template has "
                    "parts_from_files=True)"))
        if self.updates is not None and self.updates not in UPDATES:
            raise SpecError(f"updates is one of {', '.join(UPDATES)}, not {self.updates!r}")
        if self.drop is not None:
            if self.drop != "oldest":
                raise SpecError(f"drop is \"oldest\", not {self.drop!r}")
            if self.mode != "append":
                raise SpecError("drop=\"oldest\" goes with updates=\"append\": files that come and go")
            for table in tables if not self.parts_from_files else ():  # files' own ranges do not move
                if any(isinstance(array, Range) for array in table.part.arrays.values()):
                    raise SpecError(f"table {table.name!r}: drop=\"oldest\" needs x stored in the files; a range "
                                    "places each file's rows after the rows of the files before it, so a scan "
                                    "from scratch after a file was dropped would move every row")
        # The recording's own rules (ids, status codes, unique column names).
        self._recording([t._table() for t in tables])
        for table in tables:
            if table.part is not None and table.part.status and self.status_codes is None:
                raise SpecError(f"table {table.name!r} gives status, so the template lists what its codes mean "
                                "(status_codes, such as ss.VALID_ABSENT)")
        _all_safe({"files": self.files.pattern, "id": self.id, "title": self.title, "provenance": self.provenance},
                  "template")

    @property
    def mode(self) -> str:
        return self.updates or "none"

    def _recording(self, tables: list[Table]) -> RecordingSpec:
        return RecordingSpec(self.id, tables=tables, title=self.title, provenance=self.provenance, status_codes=self.status_codes)

    # -- identity (templateSha256)

    def _identity_json(self) -> dict[str, Any]:
        obj: dict[str, Any] = {"files": self.files.pattern, "updates": self.mode, "drop": self.drop}
        if self.parts_from_files:
            obj["partsFromFiles"] = True
        if self.status_codes is not None:
            obj["statusCodes"] = [{"code": c.code, "meaning": c.meaning}
                                  for c in sorted(self.status_codes, key=lambda c: c.code)]
        tables = []
        for table in sorted(self.tables, key=lambda t: t.name):
            entry = table._table()._identity_json()
            if table.part is not None:
                part = _part_to_json(table._table(), table.part, None)
                for kind in ("arrays", "status"):
                    for key, spec in (getattr(table.part, kind) or {}).items():
                        if isinstance(spec, Csv):
                            part[kind][key]["format"] = spec._identity_selection()["format"]
                entry["part"] = part
            tables.append(entry)
        obj["tables"] = tables
        return obj

    def template_sha256(self) -> str:
        """`templateSha256`: what files are read, and how; never names,
        titles, labels or units."""
        return digest(self._identity_json())

    # -- JSON

    def to_json(self, *, base: Any = None) -> dict[str, Any]:
        obj: dict[str, Any] = {"seriessource": VERSION, "kind": "template", "files": self.files.to_json(base)}
        if self.parts_from_files:
            obj["partsFromFiles"] = True
        for name in ("updates", "drop"):
            if getattr(self, name) is not None:
                obj[name] = getattr(self, name)
        obj["id"] = self.id
        if self.title is not None:
            obj["title"] = self.title
        if self.provenance is not None:
            obj["provenance"] = dict(self.provenance)
        if self.status_codes is not None:
            obj["statusCodes"] = [c.to_json() for c in self.status_codes]
        obj["tables"] = [t.to_json(base) for t in self.tables]
        return obj

    @classmethod
    def from_json(cls, obj: Any, *, base: Any = None, confine: bool | str = False) -> "RecordingSpecTemplate":
        """Reads the JSON form; a relative glob is taken from `base`. With
        `confine` (see `ss.load`), the glob and every file stay within
        `base`."""
        _expect_object(obj, "a template", {"seriessource", "kind", "files", "partsFromFiles", "updates", "drop", "id",
                                           "title", "provenance", "statusCodes", "tables"})
        if obj.get("seriessource") != VERSION:
            raise SpecError(f"this reads seriessource {VERSION} documents, not {obj.get('seriessource')!r}")
        files = obj.get("files")
        _expect_object(files, "a template's files", {"kind", "glob"})
        if files.get("kind") != "glob":
            raise SpecError(f"a template's files are a glob ({{\"kind\": \"glob\", ...}}), not {files.get('kind')!r}")
        pattern = _required(files, "glob", str, "files")
        if confine:
            if base is None:
                raise SpecError("confine keeps files within the folder of the document read: give base")
            check_relative(pattern, "the glob")
        if base is not None and not os.path.isabs(pattern):
            pattern = os.path.join(os.fspath(base), pattern)
        tables = []
        for entry in _required(obj, "tables", list, "template"):
            _expect_object(entry, "a table template", {"name", "x", "gapOver", "columns", "part"})
            name = _required(entry, "name", str, "table template")
            part = _optional(entry, "part", dict, name)
            tables.append(TableTemplate(name, columns=[Column.from_json(c) for c in _required(entry, "columns", list, name)],
                                        part=None if part is None else
                                        _part_from_json(part, entry, base, f"table template {name!r}", confine),
                                        x=_optional(entry, "x", str, name), gap_over=_optional(entry, "gapOver", str, name)))
        codes = obj.get("statusCodes")
        return cls(_required(obj, "id", str, "template"), files=Glob(pattern), tables=tables,
                   updates=_optional(obj, "updates", str, "template"), drop=_optional(obj, "drop", str, "template"),
                   title=_optional(obj, "title", str, "template"),
                   provenance=_optional(obj, "provenance", dict, "template"),
                   status_codes=None if codes is None else [StatusCode.from_json(c) for c in codes],
                   parts_from_files=bool(_optional(obj, "partsFromFiles", bool, "template")),
                   _confine=(confine, os.path.realpath(os.fspath(base))) if confine else False)

    def save(self, path: str | os.PathLike[str], *, overwrite: bool = False) -> None:
        """Writes the JSON form, the glob relative to its folder. A file
        already at `path` is a FileExistsError unless `overwrite`."""
        path = os.path.abspath(os.fspath(path))
        require_extension(path, "template", "a template")
        refuse_existing(path, overwrite)
        write_json_atomic(path, self.to_json(base=os.path.dirname(path)))

    # -- scanning (section 9)

    def scan(self, since: RecordingSpec | None = None) -> RecordingSpec:
        """A checked RecordingSpec of the matched files: from scratch, or
        `since` an earlier scan, plus what is new."""
        if since is not None and not isinstance(since, RecordingSpec):
            raise SpecError("since is a RecordingSpec this template scanned before")
        if self.parts_from_files:
            return self._scan_files(since)
        files = self.files.match()
        if since is not None:
            previous = self._previous(since)
        if since is None or self.mode == "replace":
            return self._scan_new(files, [[] for _ in self.tables], [None] * len(self.tables))
        if self.mode == "none":
            return self._unchanged(files, since, previous)
        return self._grow(files, since, previous)

    def _previous(self, since: RecordingSpec) -> list[str]:
        """The matched file of each of `since`'s parts, checking they are this
        template's part filled in for that file."""
        names = [t.name for t in self.tables]
        if sorted(t.name for t in since.tables) != sorted(names):
            raise SpecError("since was not scanned from this template: its tables differ")
        counts = {len(since.tables[n].parts) for n in names}
        if len(counts) > 1:
            raise SpecError("since was not scanned from this template: its tables have different numbers of parts")
        for table in self.tables:
            if since.tables[table.name]._identity_json() != table._table()._identity_json():
                raise SpecError(f"since was not scanned from this template: table {table.name!r} has other columns, "
                                "x or gapOver")
        files: list[str] = []
        for table in self.tables:
            for number, part in enumerate(since.tables[table.name].parts):
                matched = table.file_of(part)
                expected = table.fill(matched)
                if [(k, n, selection_key(s)) for k, n, s in expected.all_arrays()] != \
                        [(k, n, selection_key(s)) for k, n, s in part.all_arrays()] or \
                        _unplaced(expected) != _unplaced(part):
                    raise SpecError(f"since was not scanned from this template: table {table.name!r}, part "
                                    f"{number} is not its part for {matched}")
                if table is self.tables[0]:
                    files.append(matched)
                elif files[number] != matched:
                    raise SpecError("since was not scanned from this template: its tables' parts are for different "
                                    "files")
        return files

    def _unchanged(self, files: list[str], since: RecordingSpec, previous: list[str]) -> RecordingSpec:
        gone = [f for f in previous if f not in files]
        if gone:
            raise SourceMissingError(f"{gone[0]} is gone, but the template says updates=\"none\"")
        new = [f for f in files if f not in previous]
        if new:
            raise SourceChangedError(f"{new[0]} is new, but the template says updates=\"none\": files do not change")
        for table in since.tables:
            for part in table.parts:
                for _, _, spec in part.all_arrays():
                    if not ends_at_extent(spec):
                        raise SourceChangedError(f"{spec.file} has changed size, but the template says "
                                                 "updates=\"none\": files do not change")
        # since's parts, described as the template describes them now: a
        # corrected title or unit is taken up.
        return self._recording([t._table(since.tables[t.name].parts, since.tables[t.name].first_position)
                                for t in self.tables])

    def _grow(self, files: list[str], since: RecordingSpec, previous: list[str]) -> RecordingSpec:
        present = set(files)
        gone = [f for f in previous if f not in present]
        if previous and previous[-1] in gone:
            raise RowsLostError(f"{previous[-1]}, the last file read, is gone: rows written to it since may have "
                                "gone with it")
        if gone and self.drop is None:
            raise SourceRewrittenError(f"{gone[0]} is gone, but the template does not let files be dropped "
                                       "(drop=\"oldest\")")
        if gone != previous[:len(gone)]:
            kept = next(f for f in previous[:len(gone)] if f in present)
            raise SourceRewrittenError(f"{gone[-1]} is gone while {kept}, older, remains: only the oldest files "
                                       "may be dropped")
        kept = previous[len(gone):]
        if files[:len(kept)] != kept:
            early = next(f for f in files if f not in kept)
            raise SourceRewrittenError(f"{early} is new, but sorts before {kept[-1]}, already read: new files come "
                                       "after the last one")
        new_files = files[len(kept):]
        parts_before: list[list[Part]] = []
        first_positions: list[int | None] = []
        olds: list[Part | None] = []
        for table in self.tables:
            parts = list(since.tables[table.name].parts)
            dropped, parts = parts[:len(gone)], parts[len(gone):]
            position = (since.tables[table.name].first_position or 0) + sum(p.row_count for p in dropped)
            first_positions.append(position or None)
            # Every file before the last read is finished: it ends where read.
            for part in parts[:-1]:
                for kind, key, spec in part.all_arrays():
                    if not ends_at_extent(spec):
                        raise SourceRewrittenError(f"{spec.file} has changed size, but only the last file may grow "
                                                   "(updates=\"append\")")
            olds.append(parts[-1] if parts else None)
            parts_before.append(parts[:-1])
        if kept:
            last = kept[-1]
            grown = self._parts_for(last, olds, final=bool(new_files), new=False)
            parts_before = [before + [part] for before, part in zip(parts_before, grown)]
        return self._scan_new(new_files, parts_before, first_positions)

    def _scan_new(self, files: list[str], parts: list[list[Part]], first_positions: list[int | None]) -> RecordingSpec:
        """`parts` (each table's parts so far) with a part for each new file."""
        parts = [list(p) for p in parts]
        for number, matched in enumerate(files):
            is_open = self.mode == "append" and number == len(files) - 1
            try:
                made = self._parts_for(matched, [None] * len(self.tables), final=not is_open, new=True)
            except Waiting:  # only the open part waits
                break  # left for the next scan
            for table_parts, part in zip(parts, made):
                table_parts.append(part)
        tables = []
        for table, table_parts, position in zip(self.tables, parts, first_positions):
            # A range goes on from the rows of the files before.
            rows, placed = 0, []
            for part in table_parts:
                placed.append(replace(part, arrays={name: replace(array, start_row=rows) if isinstance(array, Range)
                                                    else array for name, array in part.arrays.items()}))
                rows += part.row_count
            tables.append(table._table(placed, position))
        return self._recording(tables)

    def _parts_for(self, matched: str, olds: list[Part | None], final: bool, new: bool) -> list[Part]:
        """The checked part of each table for one file: from scratch (`olds`
        None) or grown from the parts read before. The file's arrays have
        one row count; while it is the open part (not `final`), the least
        of them, extents cut to it."""
        made = []
        for table, old in zip(self.tables, olds):
            filled = table.fill(matched)
            for kind, key, spec in filled.all_arrays():
                if not os.path.exists(spec.file.path):
                    if new and not final:
                        raise Waiting(f"{spec.file.path} is not there yet")
                    raise SourceMissingError(f"{spec.file.path} is missing (the {kind}[{key!r}] of {matched})")
            growths: dict[tuple[str, str], Growth] = {}
            shared: dict[tuple[str, str], tuple[str, str]] = {}
            for members in _groups(filled, table.columns).values():
                for kind, key, _ in members[1:]:
                    shared[(kind, key)] = (members[0][0], members[0][1])
            for kind, key, spec in filled.all_arrays():
                if (kind, key) in shared:
                    continue
                before = getattr(old, kind)[key] if old is not None else None
                growths[(kind, key)] = growth(spec, before, final)
            counts = {f"{kind}[{key!r}]": g.available for (kind, key), g in growths.items()}
            rows = min(counts.values())
            if final and len(set(counts.values())) > 1:
                raise SourceChangedError(f"{matched}: its arrays have different numbers of rows: " +
                                         ", ".join(f"{n} {c}" for n, c in counts.items()))
            taken = {k: g.take(rows) for k, g in growths.items()}
            for (kind, key), lead in shared.items():
                first = taken[lead]
                taken[(kind, key)] = replace(getattr(filled, kind)[key], byte_range=first.byte_range,
                                             check=first.check)
            made.append(Part({k: taken.get(("arrays", k), v) for k, v in filled.arrays.items()},
                             status={k: taken[("status", k)] for k in filled.status} if filled.status else None,
                             row_count=rows))
        return made

    # -- files that hold their own spec (partsFromFiles)

    def _file_parts(self, path: str, spec: Any) -> list[Part]:
        """The part of each table a file's own spec gives, or SpecError if
        it is not one of this template's files. Each part keeps its own
        range, so files of runs with different starts sit in one table."""
        if not isinstance(spec, RecordingSpec):
            raise SpecError(f"{path} holds a {type(spec).__name__}, not a RecordingSpec")
        if spec.images:
            raise SpecError(f"{path} holds images ({', '.join(i.name for i in spec.images)}): a template makes tables "
                            "only, so its files hold tables only")
        if sorted(t.name for t in spec.tables) != sorted(t.name for t in self.tables):
            raise SpecError(f"{path} holds tables {sorted(t.name for t in spec.tables)}, not the template's "
                            f"{sorted(t.name for t in self.tables)}")
        def codes(c: Any) -> list[tuple[int, str]]:
            return sorted((code.code, code.meaning) for code in c or ())
        if codes(spec.status_codes) != codes(self.status_codes):
            raise SpecError(f"{path}'s status codes are not the template's")
        parts = []
        for table in self.tables:
            own = spec.tables[table.name]
            if own._identity_json() != table._table()._identity_json():
                raise SpecError(f"{path} holds other columns, x or gapOver than the template's table "
                                f"{table.name!r}")
            if len(own.parts) != 1 or own.first_position:
                raise SpecError(f"{path}'s table {table.name!r} has {len(own.parts)} parts; a file a template reads "
                                "with parts_from_files holds one part of each table, from position 0")
            part = own.parts[0]
            for kind, key, array in part.all_arrays():
                if array.check is None or not array._has_extent() or part.row_count is None:
                    raise SpecError(f"{path}'s spec is not checked (table {table.name!r}, {kind}[{key!r}]): a file "
                                    "read with parts_from_files holds a checked spec, as RecordingWriter writes")
            parts.append(part)
        return parts

    def _assemble(self, specs: list[tuple[str, Any]], first_positions: list[int | None] | None = None,
                  ) -> RecordingSpec:
        """The recording of files' own specs, in order: each one part of
        every table."""
        rows: list[list[Part]] = [self._file_parts(path, spec) for path, spec in specs]
        tables = [t._table([file_parts[n] for file_parts in rows], first_positions[n] if first_positions else None)
                  for n, t in enumerate(self.tables)]
        return self._recording(tables)

    def _load_file(self, path: str) -> Any:
        from .recordings import load

        if self._confine is False:
            return load(path)
        confine, folder = self._confine
        if os.path.commonpath([os.path.realpath(path), folder]) != folder:
            raise SpecError(f"{path} leads out of the template's folder, which a template loaded confined may not")
        return load(path, confine=confine)

    def _scan_files(self, since: RecordingSpec | None) -> RecordingSpec:
        """Every matched file's own parts; `since` checked to be a prefix of
        them, under the template's `updates` (section 11.2)."""
        files = self.files.match()
        specs = [(path, self._load_file(path)) for path in files]
        new = list(zip(*[self._file_parts(path, spec) for path, spec in specs]))  # [table][file]
        if since is None or self.mode == "replace":
            if since is not None:
                self._from_this(since)
            return self._assemble(specs)
        old = self._from_this(since)  # [file][table]
        entries = [tuple(table[n] for table in new) for n in range(len(files))]
        positions = [since.tables[t.name].first_position for t in self.tables]

        def present(entry: tuple[Part, ...]) -> bool:
            return any(os.path.exists(str(a.file)) for part in entry for _, _, a in part.all_arrays())

        def name(entry: tuple[Part, ...]) -> str:
            return str(next(a for part in entry for _, _, a in part.all_arrays()).file)

        if self.mode == "none":
            if entries != old:
                gone = [e for e in old if e not in entries]
                if gone and not present(gone[0]):
                    raise SourceMissingError(f"{name(gone[0])} is gone, but the template says updates=\"none\"")
                raise SourceChangedError("the files have changed (one appeared, or holds another spec), but the "
                                         "template says updates=\"none\": files do not change")
            return self._assemble(specs, positions)
        if old:
            last = old[-1]
            if last not in entries:
                if not present(last):
                    raise RowsLostError(f"{name(last)}, the last file read, is gone: rows written to it since may "
                                        "have gone with it")
                raise SourceRewrittenError(f"{name(last)} holds another spec than when it was read, but the template "
                                           "says updates=\"append\": files are only added")
            kept = entries.index(last) + 1
            dropped = len(old) - kept
            if dropped < 0 or old[dropped:] != entries[:kept]:
                raise SourceRewrittenError("a file sorts among those already read, or one read before holds another "
                                           "spec, but the template says updates=\"append\": new files come after the "
                                           "last one")
            if dropped and self.drop is None:
                raise SourceRewrittenError(f"{name(old[0])} is gone, but the template does not let files be dropped "
                                           "(drop=\"oldest\")")
            for entry in old[:dropped]:
                if present(entry):
                    raise SourceRewrittenError(f"{name(entry)} is gone from the files read, but still there: only "
                                               "the oldest files may be dropped, and files are not changed")
            positions = [(p or 0) + sum(entry[n].row_count for entry in old[:dropped]) or None
                         for n, p in enumerate(positions)]
        return self._assemble(specs, positions)

    def _from_this(self, since: RecordingSpec) -> list[tuple[Part, ...]]:
        """`since`'s parts, a tuple of each table's for each file, checking
        it has this template's tables, columns, x and gapOver."""
        if sorted(t.name for t in since.tables) != sorted(t.name for t in self.tables):
            raise SpecError("since was not scanned from this template: its tables differ")
        for table in self.tables:
            if since.tables[table.name]._identity_json() != table._table()._identity_json():
                raise SpecError(f"since was not scanned from this template: table {table.name!r} has other columns, "
                                "x or gapOver")
        counts = {len(since.tables[t.name].parts) for t in self.tables}
        if len(counts) > 1:
            raise SpecError("since was not scanned from this template: its tables have different numbers of parts")
        return list(zip(*[since.tables[t.name].parts for t in self.tables]))

    # -- following (section 11.1)

    def follow(self, state: str | os.PathLike[str], *, from_scratch: bool = False) -> "Follow":
        """The rows since this output last read, given as `new.spec` in a
        `with` block; how far it got is saved at `state` when the block ends
        without raising."""
        state = os.path.abspath(os.fspath(state))
        require_extension(state, "followerState", "a follower's state")
        return Follow(self, state, from_scratch)


def _unplaced(part: Part) -> dict[str, Range]:
    """A part's ranges as a template writes them: before a scan places them."""
    return {name: replace(array, start_row=0) for name, array in part.arrays.items() if isinstance(array, Range)}


def _located(spec: RecordingSpec) -> dict[str, Any]:
    """A scanned spec's JSON without what may be corrected without starting
    again: id, title, provenance, signatures, labels, units, descriptions,
    status labels, markers and colours."""
    obj = spec.to_json()
    for name in ("id", "title", "provenance", "signatures"):
        obj.pop(name, None)
    if "statusCodes" in obj:
        obj["statusCodes"] = [{"code": c.code, "meaning": c.meaning} for c in spec.status_codes]
    for entry, table in zip(obj["tables"], spec.tables):
        entry["columns"] = [c._identity_json() for c in table.columns]
    return obj


# --- the follower ---------------------------------------------------------------------


def _read_state(path: str) -> dict[str, Any] | None:
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except FileNotFoundError:
        return None
    obj = read_json(data, path)
    _expect_object(obj, f"{path}", {"seriessource", "kind", "template", "version", "spec"})
    if obj.get("kind") != "followerState":
        raise SpecError(f"{path} is not a follower's state (its kind is {obj.get('kind')!r})")
    return obj


def _state_spec(obj: dict[str, Any], path: str, confine: bool | str = False) -> RecordingSpec:
    """The scanned spec a state file holds (`ss.load`); its paths are
    absolute, so confined it raises."""
    if obj.get("seriessource") != VERSION:
        raise SpecError(f"this reads seriessource {VERSION} documents, not {obj.get('seriessource')!r}")
    return RecordingSpec.from_json(_required(obj, "spec", dict, path), base=os.path.dirname(path) if confine else None,
                                   confine=confine)


class Follow:
    """`with template.follow(state) as new`: `new.spec` the rows to read,
    `new.scanned` all of them, `new.from_scratch` and `new.reason`."""

    def __init__(self, template: RecordingSpecTemplate, state: str, from_scratch: bool) -> None:
        self.template = template
        self.state = state
        self._asked = from_scratch
        self._lock: Any = None

    def __enter__(self) -> "Follow":
        from filelock import FileLock

        self._lock = FileLock(self.state + ".lock")
        self._lock.acquire()
        try:
            self._start()
        except BaseException:
            self._lock.release()
            raise
        return self

    def _start(self) -> None:
        template = self.template
        obj = _read_state(self.state)
        self._version = 0 if obj is None else _required(obj, "version", int, self.state)
        saved = None
        if obj is not None and not self._asked:
            if obj.get("template") != template.template_sha256():
                raise SpecError(f"{self.state} was saved for another template (another glob, columns or x): "
                                "delete it with its output, or follow with from_scratch=True")
            saved = _state_spec(obj, self.state)
        if self._asked:
            self.reason = "asked"
        elif saved is None:
            self.reason = "first"
        else:
            self.reason = None
        scanned = template.scan() if saved is None else template.scan(since=saved)
        if saved is not None and template.mode == "replace" and _located(scanned) != _located(saved):
            self.reason = "replaced"
        self.from_scratch = self.reason is not None
        self.scanned = scanned
        self.spec = scanned if self.from_scratch else scanned.after(saved)

    def __exit__(self, kind: Any, error: Any, trace: Any) -> None:
        try:
            if kind is None:
                obj = _read_state(self.state)
                found = 0 if obj is None else obj.get("version")
                if found != self._version:
                    raise FollowerConflictError(f"{self.state} was saved by another process while this one read "
                                                f"(version {found}, not {self._version}): nothing was saved")
                write_json_atomic(self.state, {"seriessource": VERSION, "kind": "followerState",
                                           "template": self.template.template_sha256(), "version": self._version + 1,
                                           "spec": self.scanned.to_json()})
        finally:
            self._lock.release()


__all__ = ["FILE", "FilePattern", "Follow", "Glob", "RecordingSpecTemplate", "TableTemplate"]
