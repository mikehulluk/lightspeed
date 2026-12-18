"""Level 3: `RecordingSpecTemplate`, a rule that makes a recording from files
that come and go (doc/seriessource.md, sections 8, 9 and 11).

`scan()` fills the template's part in for every matched file and gives an
ordinary, checked `RecordingSpec`; `scan(since=)` extends an earlier one,
reading one block and the new bytes; `follow(state=)` keeps how far an
output has got.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping

from .arrays import ArraySpec, _all_safe, _expect_object, _optional, _os_error, _required, selection_key
from .canonical import digest
from .csvarrays import CsvColumn
from .errors import (
    FollowerConflictError,
    RowsLostError,
    SourceChangedError,
    SourceMissingError,
    SourceRewrittenError,
    SpecError,
)
from .files import FILE, FilePattern, Path, require_extension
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
)
from .timeindex import Index, IrregularArray, IrregularCalendar, IrregularTime, index_from_json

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
    """A template's table: columns sharing an index, and one part written
    with file patterns (`ss.FILE`, `ss.FilePattern(...)`), filled in for each
    matched file."""

    name: str
    index: Index
    columns: Iterable[Column]
    part: Part

    def __post_init__(self) -> None:
        if not isinstance(self.part, Part):
            raise SpecError(f"table template {self.name!r}: part is an ss.Part")
        # The table's own rules (columns, index column, the part's arrays).
        table = Table(self.name, self.index, self.columns, [self.part])
        object.__setattr__(self, "columns", table.columns)
        where = f"table template {self.name!r}"
        part = self.part
        for name in ("start", "start_row", "row_count"):
            if getattr(part, name) is not None:
                raise SpecError(f"{where}: its part has no {name}: scan gives it")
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

    def _table(self) -> Table:
        return Table(self.name, self.index, self.columns, [])

    def fill(self, matched: str) -> Part:
        """The part for one matched file, unchecked."""
        def filled(spec: ArraySpec) -> ArraySpec:
            return replace(spec, file=spec.file.fill(matched))
        part = self.part
        return Part({k: filled(v) for k, v in part.arrays.items()},
                    {k: filled(v) for k, v in part.status.items()} if part.status else None)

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
        return {"name": self.name, "index": self.index.to_json(), "columns": [c.to_json() for c in self.columns],
                "part": _part_to_json(self._table(), self.part, base)}


@dataclass(frozen=True)
class RecordingSpecTemplate:
    """A rule that makes a `RecordingSpec` from the files a glob matches
    (section 8)."""

    files: Glob
    tables: Iterable[TableTemplate]
    id: str
    updates: str | None = None  # none (default), append, replace
    drop: str | None = None  # oldest
    title: str | None = None
    provenance: Mapping[str, Any] | None = None
    status_codes: Iterable[StatusCode] | None = None
    _folder: str | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.files, Glob):
            object.__setattr__(self, "files", Glob(self.files))
        tables = tuple(self.tables)
        if not tables or not all(isinstance(t, TableTemplate) for t in tables):
            raise SpecError("a template has at least one table, each an ss.TableTemplate")
        object.__setattr__(self, "tables", tables)
        if self.updates is not None and self.updates not in UPDATES:
            raise SpecError(f"updates is one of {', '.join(UPDATES)}, not {self.updates!r}")
        if self.drop is not None:
            if self.drop != "oldest":
                raise SpecError(f"drop is \"oldest\", not {self.drop!r}")
            if self.mode != "append":
                raise SpecError("drop=\"oldest\" goes with updates=\"append\": files that come and go")
            for table in tables:
                if not isinstance(table.index, (IrregularTime, IrregularCalendar, IrregularArray)):
                    raise SpecError(f"table {table.name!r}: drop=\"oldest\" needs an index that takes its times from "
                                    "a column; with a regular index, each file's startRow counts the rows before it, "
                                    "so dropping a file would move every row")
        # The recording's own rules (ids, status codes, unique column names).
        self._recording([t._table() for t in tables])
        for table in tables:
            if table.part.status and self.status_codes is None:
                raise SpecError(f"table {table.name!r} gives status, so the template lists what its codes mean "
                                "(status_codes, such as ss.VALID_INVALID)")
        _all_safe({"files": self.files.pattern, "id": self.id, "title": self.title, "provenance": self.provenance},
                  "template")

    @property
    def mode(self) -> str:
        return self.updates or "none"

    def _recording(self, tables: list[Table]) -> RecordingSpec:
        return RecordingSpec(self.id, tables, self.title, self.provenance, self.status_codes)

    # -- identity (templateSha256)

    def identity_json(self) -> dict[str, Any]:
        obj: dict[str, Any] = {"files": self.files.pattern, "updates": self.mode, "drop": self.drop}
        if self.status_codes is not None:
            obj["statusCodes"] = [{"code": c.code, "meaning": c.meaning}
                                  for c in sorted(self.status_codes, key=lambda c: c.code)]
        tables = []
        for table in sorted(self.tables, key=lambda t: t.name):
            part = _part_to_json(table._table(), table.part, None)
            for kind in ("arrays", "status"):
                for key, spec in (getattr(table.part, kind) or {}).items():
                    if isinstance(spec, CsvColumn):
                        part[kind][key]["format"] = spec._identity_selection()["format"]
            tables.append({"name": table.name, "index": table.index.filled_json(),
                           "columns": [c.identity_json() for c in table.columns], "part": part})
        obj["tables"] = tables
        return obj

    def identity(self) -> str:
        """`templateSha256`: what files are read, and how; never names,
        titles, labels or units."""
        return digest(self.identity_json())

    # -- JSON

    def to_json(self, *, base: Any = None) -> dict[str, Any]:
        obj: dict[str, Any] = {"seriessource": VERSION, "kind": "template", "files": self.files.to_json(base)}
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
    def from_json(cls, obj: Any, *, base: Any = None) -> "RecordingSpecTemplate":
        _expect_object(obj, "a template", {"seriessource", "kind", "files", "updates", "drop", "id", "title",
                                           "provenance", "statusCodes", "tables"})
        _all_safe(obj, "template")
        if obj.get("seriessource") != VERSION:
            raise SpecError(f"this reads seriessource {VERSION} documents, not {obj.get('seriessource')!r}")
        files = obj.get("files")
        _expect_object(files, "a template's files", {"kind", "glob"})
        if files.get("kind") != "glob":
            raise SpecError(f"a template's files are a glob ({{\"kind\": \"glob\", ...}}), not {files.get('kind')!r}")
        pattern = _required(files, "glob", str, "files")
        if base is not None and not os.path.isabs(pattern):
            pattern = os.path.join(os.fspath(base), pattern)
        tables = []
        for entry in _required(obj, "tables", list, "template"):
            _expect_object(entry, "a table template", {"name", "index", "columns", "part"})
            name = _required(entry, "name", str, "table template")
            tables.append(TableTemplate(name, index_from_json(entry.get("index")),
                                        [Column.from_json(c) for c in _required(entry, "columns", list, name)],
                                        _part_from_json(_required(entry, "part", dict, name), entry, base,
                                                        f"table template {name!r}")))
        codes = obj.get("statusCodes")
        return cls(Glob(pattern), tables, _required(obj, "id", str, "template"),
                   _optional(obj, "updates", str, "template"), _optional(obj, "drop", str, "template"),
                   _optional(obj, "title", str, "template"), _optional(obj, "provenance", dict, "template"),
                   None if codes is None else [StatusCode.from_json(c) for c in codes],
                   os.path.abspath(os.fspath(base)) if base is not None else None)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Writes the JSON form, the glob relative to its folder."""
        path = os.path.abspath(os.fspath(path))
        require_extension(path, "template", "a template")
        _write_atomic(path, self.to_json(base=os.path.dirname(path)))

    # -- scanning (section 9)

    def scan(self, since: RecordingSpec | None = None) -> RecordingSpec:
        """A checked RecordingSpec of the matched files: from scratch, or
        `since` an earlier scan, plus what is new."""
        if since is not None and not isinstance(since, RecordingSpec):
            raise SpecError("since is a RecordingSpec this template scanned before")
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
        counts = {len(since.table(n).parts) for n in names}
        if len(counts) > 1:
            raise SpecError("since was not scanned from this template: its tables have different numbers of parts")
        for table in self.tables:
            old = since.table(table.name)
            if [c.identity_json() for c in old.columns] != [c.identity_json() for c in table.columns] or \
                    old.index.identity_json() != table.index.identity_json():
                raise SpecError(f"since was not scanned from this template: table {table.name!r} has other columns "
                                "or another index")
        files: list[str] = []
        for table in self.tables:
            for number, part in enumerate(since.table(table.name).parts):
                matched = table.file_of(part)
                expected = table.fill(matched)
                if [(k, n, selection_key(s)) for k, n, s in expected.all_arrays()] != \
                        [(k, n, selection_key(s)) for k, n, s in part.all_arrays()]:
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
        return self._recording([Table(t.name, t.index, t.columns, since.table(t.name).parts,
                                      since.table(t.name).first_position) for t in self.tables])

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
            parts = list(since.table(table.name).parts)
            dropped, parts = parts[:len(gone)], parts[len(gone):]
            position = (since.table(table.name).first_position or 0) + sum(p.row_count for p in dropped)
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
            if table.index.regular:
                rows, placed = 0, []
                for part in table_parts:
                    placed.append(replace(part, start_row=rows))
                    rows += part.row_count
                table_parts = placed
            tables.append(Table(table.name, table.index, table.columns, table_parts, position))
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
            made.append(Part({k: taken[("arrays", k)] for k in filled.arrays},
                             {k: taken[("status", k)] for k in filled.status} if filled.status else None,
                             row_count=rows))
        return made

    # -- following (section 11.1)

    def follow(self, state: str | os.PathLike[str], *, from_scratch: bool = False) -> "Follow":
        """The rows since this output last read, given as `new.spec` in a
        `with` block; how far it got is saved at `state` when the block ends
        without raising."""
        state = os.path.abspath(os.fspath(state))
        require_extension(state, "followerState", "a follower's state")
        return Follow(self, state, from_scratch)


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
        entry["columns"] = [c.identity_json() for c in table.columns]
    return obj


def _write_atomic(path: str, obj: Any) -> None:
    folder = os.path.dirname(path)
    handle, temporary = tempfile.mkstemp(dir=folder, prefix=".", suffix=".part")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


# --- the follower ---------------------------------------------------------------------


def _read_state(path: str) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as handle:
            obj = json.load(handle)
    except FileNotFoundError:
        return None
    except ValueError as error:
        raise SpecError(f"{path} is not a follower's state: {error}") from None
    _expect_object(obj, f"{path}", {"seriessource", "kind", "template", "version", "spec"})
    if obj.get("kind") != "followerState":
        raise SpecError(f"{path} is not a follower's state (its kind is {obj.get('kind')!r})")
    return obj


def _state_spec(obj: dict[str, Any], path: str) -> RecordingSpec:
    """The scanned spec a state file holds (`ss.load`)."""
    if obj.get("seriessource") != VERSION:
        raise SpecError(f"this reads seriessource {VERSION} documents, not {obj.get('seriessource')!r}")
    return RecordingSpec.from_json(_required(obj, "spec", dict, path))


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
            if obj.get("template") != template.identity():
                raise SpecError(f"{self.state} was saved for another template (another glob, columns or index): "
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
                _write_atomic(self.state, {"seriessource": VERSION, "kind": "followerState",
                                           "template": self.template.identity(), "version": self._version + 1,
                                           "spec": self.scanned.to_json()})
        finally:
            self._lock.release()


__all__ = ["FILE", "FilePattern", "Follow", "Glob", "RecordingSpecTemplate", "TableTemplate"]
