"""Level 2: `RecordingSpec`, how arrays make a recording (doc/seriessource.md,
section 7): tables of columns, each perhaps ordered along one of them (its
`x`), in parts.

Everything that needs no file is checked when a spec is made (`SpecError`);
files are opened only when read (`reading.py`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import KW_ONLY, dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Mapping

from .arrays import (
    DATA_TYPES,
    ArraySpec,
    _plain_int,
    array_from_json,
    check_confine,
)
from .jsontext import _all_safe, _expect_object, _optional, _required, _safe
from .canonical import digest
from .colors import is_color
from .csvarrays import Csv
from .errors import SourceChangedError, SpecError
from .jsontext import read_json
from .files import (EXTENSIONS, FilePattern, Path, SelfFile, Url, document_kind, refuse_existing,
                    require_extension, write_json_atomic)
from .hashing import BLOCK_ROWS
from .images import Image, check_length
from .ranges import (
    CALENDAR_TYPES,
    PERIODS,
    X_TYPES,
    Range,
    RangeX,
    _anchor,
    _time_zone,
    exact,
    gap_text,
    parse_gap,
    period_kind,
    resolve_range,
)

if TYPE_CHECKING:
    from .templates import RecordingSpecTemplate

VERSION = 1
# What a signature over a spec signs begins with this (signing_digest).
SIGNATURE_DOMAIN = b"seriessource-signature-v1\0"
MEANINGS = ("valid", "skip", "absent")
_MAX_ABSENT = 30

# A recording's or template's id: safe as a file name and in a limelight
# reference (`id['column']`). Its first character excludes "." and "..".
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def is_id(value: Any) -> bool:
    """Whether `value` is an id, a recording's or template's (and pfig's)."""
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def check_id(value: Any, what: str) -> None:
    if not is_id(value):
        raise SpecError(f"{what}'s id is a letter or digit, then letters, digits, '.', '_' or '-' "
                        f"(such as \"rig-2\"), not {value!r}")

# How an absent row is drawn (section 7.6).
MARKERS = ("cross", "circle", "square", "triangle", "diamond", "none")


# --- status codes and columns --------------------------------------------------


@dataclass(frozen=True)
class StatusCode:
    """What a status code means (section 7.6): `valid`, `skip` or `absent`,
    with a label, and for `absent` codes how they are drawn."""

    code: int
    meaning: str
    _: KW_ONLY
    label: str | None = None
    marker: str | None = None
    color: str | None = None

    def __post_init__(self) -> None:
        if not _plain_int(self.code):
            raise SpecError(f"a status code is a whole number, not {self.code!r}")
        _safe(int(self.code), "a status code")
        object.__setattr__(self, "code", int(self.code))
        if self.meaning not in MEANINGS:
            raise SpecError(f"status code {self.code}'s meaning is one of {', '.join(MEANINGS)}, not {self.meaning!r}")
        if not isinstance(self.label, str) or not self.label:
            raise SpecError(f"status code {self.code} needs a label, such as \"ok\" or \"dropout\"")
        for name in ("marker", "color"):
            if getattr(self, name) is not None:
                if not isinstance(getattr(self, name), str):
                    raise SpecError(f"status code {self.code}'s {name} is text")
                if self.meaning != "absent":
                    raise SpecError(f"status code {self.code} means {self.meaning}, so it has no {name}: only "
                                    "absent rows are drawn with one")
        if self.marker is not None and self.marker not in MARKERS:
            raise SpecError(f"status code {self.code}'s marker is one of {', '.join(MARKERS)}, not {self.marker!r}")
        if self.color is not None and not is_color(self.color):
            raise SpecError(f"status code {self.code}'s color is #rrggbb, #rrggbbaa or a CSS colour name "
                            f"(\"red\", \"darkorange\"), not {self.color!r}")
        _all_safe(self.to_json(), f"status code {self.code}")

    def to_json(self) -> dict[str, Any]:
        obj: dict[str, Any] = {"code": self.code, "meaning": self.meaning, "label": self.label}
        for name in ("marker", "color"):
            if getattr(self, name) is not None:
                obj[name] = getattr(self, name)
        return obj

    @classmethod
    def from_json(cls, obj: Any) -> "StatusCode":
        _expect_object(obj, "a status code", {"code", "meaning", "label", "marker", "color"})
        return cls(_required(obj, "code", int, "status code"), _required(obj, "meaning", str, "status code"),
                   label=_optional(obj, "label", str, "status code"), marker=_optional(obj, "marker", str, "status code"),
                   color=_optional(obj, "color", str, "status code"))


VALID_ABSENT = (StatusCode(0, "valid", label="valid"), StatusCode(1, "absent", label="absent"))


@dataclass(frozen=True)
class Column:
    """A column of a table: its name and type, and what describes it."""

    name: str
    dtype: str
    _: KW_ONLY
    label: str | None = None
    unit: str | None = None
    description: str | None = None
    nullable: bool | None = None
    categories: Mapping[int, str] | None = None  # code: label, in the order shown
    time_zone: str | None = None  # date, calendarPeriod: where a day begins (an IANA name)
    render_anchor: str | None = None  # date, calendarPeriod: periodStart (default), periodMidpoint, periodEnd

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise SpecError("a column has a name")
        if self.dtype not in DATA_TYPES:
            raise SpecError(f"column {self.name!r}: dtype is one of {', '.join(DATA_TYPES)}, not {self.dtype!r}")
        for name in ("label", "unit", "description"):
            if getattr(self, name) is not None and not isinstance(getattr(self, name), str):
                raise SpecError(f"column {self.name!r}: {name} is text")
        if self.nullable is not None and not isinstance(self.nullable, bool):
            raise SpecError(f"column {self.name!r}: nullable is true or false")
        if self.categories is not None:
            if self.dtype != "category":
                raise SpecError(f"column {self.name!r} has categories, so its dtype is category, not {self.dtype!r}")
            if not isinstance(self.categories, Mapping) or not self.categories:
                raise SpecError(f"column {self.name!r}: categories map each code to its label")
            categories = {}
            for code, label in self.categories.items():
                if not _plain_int(code):
                    raise SpecError(f"column {self.name!r}: category codes are whole numbers, not {code!r}")
                _safe(int(code), f"column {self.name!r}'s category code")
                if not isinstance(label, str) or not label:
                    raise SpecError(f"column {self.name!r}: category {code}'s label is text")
                categories[int(code)] = label
            if len(set(categories.values())) != len(categories):
                raise SpecError(f"column {self.name!r}: two categories have one label")
            object.__setattr__(self, "categories", categories)
        where = f"column {self.name!r}"
        if (self.time_zone is not None or self.render_anchor is not None) and self.dtype not in CALENDAR_TYPES:
            raise SpecError(f"{where}: timeZone and renderAnchor say where a calendar column's periods are, so its "
                            f"dtype is date or calendarPeriod, not {self.dtype!r}")
        _time_zone(self.time_zone, f"{where}'s timeZone")
        _anchor(self.render_anchor, where)
        if self.dtype == "date" and self.unit is not None and self.unit not in PERIODS:
            raise SpecError(f"{where}: a date column's unit is the period each date begins, one of "
                            f"{', '.join(PERIODS)}, not {self.unit!r}")
        _all_safe(self.to_json(), "a column")

    @property
    def is_nullable(self) -> bool:
        return bool(self.nullable)

    def _open_type(self) -> tuple[str, bool]:
        """The type its arrays are opened as (section 7.1): its own, except
        that a category column with categories holds integer codes."""
        if self.categories is not None:
            return "integer", self.is_nullable
        return self.dtype, self.is_nullable

    def __repr__(self) -> str:
        extra = "".join(f", {name}={getattr(self, name)!r}" for name in
                        ("label", "unit", "description", "nullable", "categories", "time_zone", "render_anchor")
                        if getattr(self, name) is not None)
        return f"Column({self.name!r}, {self.dtype!r}{extra})"

    def to_json(self) -> dict[str, Any]:
        obj: dict[str, Any] = {"name": self.name, "dtype": self.dtype}
        for name in ("label", "unit", "description", "nullable"):
            if getattr(self, name) is not None:
                obj[name] = getattr(self, name)
        if self.categories is not None:
            obj["categories"] = [{"code": code, "label": label} for code, label in self.categories.items()]
        for name, key in (("time_zone", "timeZone"), ("render_anchor", "renderAnchor")):
            if getattr(self, name) is not None:
                obj[key] = getattr(self, name)
        return obj

    def _identity_json(self) -> dict[str, Any]:
        """What its values, and where a calendar draws them, depend on: its
        name and type, a date's period, a calendar's anchor and time zone;
        never its label, description or a number's unit."""
        obj: dict[str, Any] = {"name": self.name, "dtype": self.dtype,
                               "nullable": self.is_nullable and self.dtype != "double"}
        if self.categories is not None:
            obj["categories"] = [{"code": code, "label": label} for code, label in sorted(self.categories.items())]
        if self.dtype == "date":
            obj["unit"] = period_kind(self)
        if self.dtype in CALENDAR_TYPES:
            obj["renderAnchor"] = self.render_anchor or "periodStart"
            if self.time_zone is not None:
                obj["timeZone"] = self.time_zone
        return obj

    @classmethod
    def from_json(cls, obj: Any) -> "Column":
        _expect_object(obj, "a column", {"name", "dtype", "label", "unit", "description", "nullable", "categories",
                                         "timeZone", "renderAnchor"})
        where = f"column {obj.get('name')!r}"
        categories = None
        if obj.get("categories") is not None:
            categories = {}
            for entry in _required(obj, "categories", list, where):
                _expect_object(entry, f"{where}'s category", {"code", "label"})
                code = _required(entry, "code", int, f"{where}'s category")
                if code in categories:
                    raise SpecError(f"{where} lists category code {code} twice")
                categories[code] = _required(entry, "label", str, f"{where}'s category")
        return cls(_required(obj, "name", str, "a column"), _required(obj, "dtype", str, where),
                   label=_optional(obj, "label", str, where), unit=_optional(obj, "unit", str, where),
                   description=_optional(obj, "description", str, where), nullable=_optional(obj, "nullable", bool, where), categories=categories,
                   time_zone=_optional(obj, "timeZone", str, where), render_anchor=_optional(obj, "renderAnchor", str, where))


class Columns(tuple):
    """A table's columns, in order; `columns["force"]` finds one by name."""

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            return self._by_name()[key]
        return super().__getitem__(key)

    def _by_name(self) -> dict[str, Any]:
        """Each name's first column, made once (the tuple is immutable)."""
        try:
            return self.__dict__["_index"]
        except KeyError:
            by_name: dict[str, Any] = {}
            for column in self:
                by_name.setdefault(column.name, column)
            self.__dict__["_index"] = by_name
            return by_name

    def names(self) -> list[str]:
        return [column.name for column in self]


class Images(Columns):
    """A recording's images, in order; `images["spectrogram"]` finds one by
    name."""


class Tables(Columns):
    """A recording's tables, in order; `tables["fast"]` finds one by name."""


# --- parts and tables ------------------------------------------------------------


@dataclass(frozen=True)
class Part:
    """Consecutive rows of every column of a table (section 7.1): `arrays`
    maps each column to a level-1 spec, or the x column to an `ss.Range`;
    `status` (optional) a column to a spec of its status codes; `row_count`
    how many rows it has (needed when its only array is a range)."""

    arrays: Mapping[str, ArraySpec | Range]
    _: KW_ONLY
    status: Mapping[str, ArraySpec] | None = None
    row_count: int | None = None

    def __post_init__(self) -> None:
        for name in ("arrays", "status"):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, Mapping) or not all(isinstance(k, str) for k in value):
                raise SpecError(f"a part's {name} maps column names to level-1 specs")
            for key, spec in value.items():
                if not isinstance(spec, ArraySpec) and not (name == "arrays" and isinstance(spec, Range)):
                    raise SpecError(f"a part's {name}[{key!r}] is a level-1 spec (ss.Hdf5, ss.Npy, ss.Raw, "
                                    f"ss.Csv){' or an ss.Range' if name == 'arrays' else ''}, not "
                                    f"{type(spec).__name__}")
            object.__setattr__(self, name, dict(value))
        if self.status is not None and not self.status:
            object.__setattr__(self, "status", None)
        if self.row_count is not None:
            if not _plain_int(self.row_count) or self.row_count < 0:
                raise SpecError("a part's rowCount is a whole number from 0")
            object.__setattr__(self, "row_count", int(self.row_count))

    def all_arrays(self) -> Iterator[tuple[str, str, ArraySpec]]:
        """("arrays" or "status", column, spec) for every array read from a
        file, data columns first, each by column name (so the order a
        mapping was given in, or read in, never matters): a range has no
        file, so is not one."""
        for key in sorted(self.arrays):
            if isinstance(self.arrays[key], ArraySpec):
                yield "arrays", key, self.arrays[key]
        for key in sorted(self.status or {}):
            yield "status", key, self.status[key]

    def _known_count(self) -> int | None:
        """Its row count when no file is needed: `row_count`, else a binary
        array's `rows` extent."""
        if self.row_count is not None:
            return self.row_count
        for _, _, spec in self.all_arrays():
            if not isinstance(spec, Csv) and spec.rows is not None:
                return spec.rows[1] - spec.rows[0]
        return None


@dataclass(frozen=True)
class Table:
    """Columns in parts (section 7.1). `x` names the column its rows are
    ordered along (section 7.2), or None: rows only. `gap_over`, in the x
    column's units, is how far apart neighbouring rows may be before a
    break is drawn."""

    name: str
    _: KW_ONLY
    columns: Iterable[Column]
    parts: Iterable[Part] = ()
    x: str | None = None
    gap_over: Any = None
    first_position: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise SpecError("a table has a name")
        where = f"table {self.name!r}"
        if isinstance(self.columns, (str, Column)) or not isinstance(self.columns, Iterable):
            raise SpecError(f"{where}: columns is a list of ss.Column")
        columns = Columns(self.columns)
        if not columns or not all(isinstance(c, Column) for c in columns):
            raise SpecError(f"{where} has columns, each an ss.Column")
        if len(set(columns.names())) != len(columns):
            raise SpecError(f"{where} names a column twice")
        object.__setattr__(self, "columns", columns)
        parts = tuple(self.parts)
        if not all(isinstance(p, Part) for p in parts):
            raise SpecError(f"{where}: parts are ss.Part")
        object.__setattr__(self, "parts", parts)
        if self.first_position is not None and (not _plain_int(self.first_position) or self.first_position < 0):
            raise SpecError(f"{where}: firstPosition is a whole number from 0")
        object.__setattr__(self, "gap_over", gap_text(self.gap_over, f"{where}'s gapOver"))
        _all_safe({"name": self.name, "x": self.x, "gapOver": self.gap_over}, "a table")
        self._check_x(where)
        ranges = []
        for number, part in enumerate(parts):
            ranges.append(self._check_part(part, f"{where}, part {number}"))
        object.__setattr__(self, "_ranges", tuple(ranges))
        self._check_order(where)

    def _check_x(self, where: str) -> None:
        if self.x is None:
            if self.gap_over is not None:
                raise SpecError(f"{where}: gapOver is in its x column's units, so it goes with x")
            return
        if not isinstance(self.x, str) or self.x not in self.columns.names():
            raise SpecError(f"{where}: x names one of its columns ({', '.join(map(repr, self.columns.names()))}), "
                            f"not {self.x!r}")
        column = self.columns[self.x]
        if column.dtype not in X_TYPES:
            raise SpecError(f"{where}: its x column {self.x!r} orders its rows, so its dtype is one of "
                            f"{', '.join(X_TYPES)}, not {column.dtype!r} (to plot against it, a plot picks it as "
                            "its x; a table need not)")
        if column.is_nullable:
            raise SpecError(f"{where}: its x column {self.x!r} may not be nullable: every row has a place")
        if self.gap_over is not None:
            parse_gap(self.gap_over, column, where)

    @property
    def x_column(self) -> Column | None:
        """The column its rows are ordered along, or None."""
        return None if self.x is None else self.columns[self.x]

    @property
    def row_count(self) -> int | None:
        """Its rows, the sum of its parts' `row_count`; None when a part's is
        not known (a spec not checked)."""
        counts = [part.row_count for part in self.parts]
        return None if None in counts else sum(counts)

    def _range_x(self, part: int) -> RangeX | None:
        """Part `part`'s x range, exactly, or None if its x is stored or it
        has no x."""
        return self._ranges[part]

    def gap(self) -> Any:
        """`gap_over`, exactly: seconds for datetime, days for a calendar, a
        number for a number column; or None."""
        return None if self.gap_over is None else parse_gap(self.gap_over, self.x_column, "gapOver")

    def _check_part(self, part: Part, where: str) -> RangeX | None:
        names = self.columns.names()
        if set(part.arrays) != set(names):
            missing = [n for n in names if n not in part.arrays]
            extra = [n for n in part.arrays if n not in names]
            raise SpecError(f"{where}: its arrays must be its table's columns" +
                            (f"; no array for {', '.join(map(repr, missing))}" if missing else "") +
                            (f"; {', '.join(map(repr, extra))} is not a column" if extra else ""))
        resolved = None
        for name, spec in part.arrays.items():
            if isinstance(spec, Range):
                if name != self.x:
                    raise SpecError(f"{where}: arrays[{name!r}] is a range, which only the table's x column may be"
                                    + (f" (x is {self.x!r})" if self.x is not None else " (it has no x)"))
                resolved = resolve_range(spec, self.columns[name], where)
            elif spec.unit is not None and self.columns[name].dtype != "datetime":
                raise SpecError(f"{where}: arrays[{name!r}] counts {spec.unit} from {spec.origin}, so it holds "
                                f"datetimes; its column is {self.columns[name].dtype}")
        for key in part.status or {}:
            if key not in names:
                raise SpecError(f"{where}: status is given for {key!r}, which is not a column")
            if key == self.x:
                raise SpecError(f"{where}: the x column {key!r} has no status: every row has a place")
        counts = {}
        for kind, key, spec in part.all_arrays():
            if not isinstance(spec, Csv) and spec.rows is not None:
                counts[f"{kind}[{key!r}]"] = spec.rows[1] - spec.rows[0]
        if part.row_count is not None:
            counts["rowCount"] = part.row_count
        if len(set(counts.values())) > 1:
            raise SpecError(f"{where}: its row counts differ: " +
                            ", ".join(f"{name} {count}" for name, count in counts.items()))
        if not any(True for _ in part.all_arrays()) and part.row_count is None:
            raise SpecError(f"{where}: its only array is a range, which has no rows of its own: give its rowCount")
        return resolved

    def _check_order(self, where: str) -> None:
        """Range parts whose counts are known follow one another strictly,
        and a calendarPeriod's ranges are of one kind of period (section
        7.3). Stored x is checked when read."""
        kinds = {r.first.kind for r in self._ranges if r is not None and r.kind == "period"}
        if len(kinds) > 1:
            raise SpecError(f"{where}: its x ranges are in {' and '.join(sorted(kinds))}s; a column holds one kind "
                            "of period")
        last, before = None, None
        for number, part in enumerate(self.parts):
            count = part._known_count()
            if count == 0:
                continue
            resolved = self._ranges[number]
            if count is None or resolved is None:
                last = None  # checked when read
                continue
            if last is not None and not resolved.key(0) > last:
                raise SpecError(f"{where}: part {number} begins before part {before} ends; parts may not overlap, "
                                "and are listed in order of x")
            last, before = resolved.key(count - 1), number

    def array_identity(self, part: int, kind: str, name: str) -> str:
        """The identity (section 7.5) of one of its arrays, read as level 2
        reads it: `kind` "arrays" at its column's type, or "status" as
        "integer" codes. `part` is the part's number. A range's is its exact
        first value, step and the part's row count (opening a file of the
        part for the count if it is not known). An unknown part, kind or
        name raises (IndexError, SpecError, KeyError)."""
        if not _plain_int(part) or not 0 <= part < len(self.parts):
            raise IndexError(f"table {self.name!r} has {len(self.parts)} parts; no part {part!r}")
        if kind not in ("arrays", "status"):
            raise SpecError(f"an array's kind is \"arrays\" or \"status\", not {kind!r}")
        arrays = getattr(self.parts[part], kind) or {}
        if name not in arrays:
            raise KeyError(f"table {self.name!r}, part {part} has no {kind}[{name!r}]")
        if isinstance(arrays[name], Range):
            return digest(self._ranges[part]._identity_json(self._count(part)))
        dtype, nullable = _open_type(self, name, kind)
        return arrays[name].identity(dtype, nullable=nullable)

    def _count(self, number: int) -> int:
        """Part `number`'s row count: known, or its first file array's length."""
        part = self.parts[number]
        count = part._known_count()
        if count is None:
            kind, name, spec = next(part.all_arrays())
            dtype, nullable = _open_type(self, name, kind)
            with spec.open(dtype, nullable=nullable) as reader:
                count = reader.length
        return count

    def to_json(self, *, base: Any = None, self_path: Any = None) -> dict[str, Any]:
        obj: dict[str, Any] = {"name": self.name}
        if self.x is not None:
            obj["x"] = self.x
        if self.gap_over is not None:
            obj["gapOver"] = self.gap_over
        obj["columns"] = [c.to_json() for c in self.columns]
        obj["parts"] = [_part_to_json(self, part, base, self_path) for part in self.parts]
        if self.first_position is not None:
            obj["firstPosition"] = self.first_position
        return obj

    def _identity_json(self) -> dict[str, Any]:
        """Its name, x, gapOver (exactly) and columns, as dataSha256 holds
        them, without parts: what must match for parts to be one table's."""
        obj: dict[str, Any] = {"name": self.name, "x": self.x}
        gap = self.gap()
        if gap is not None:
            dtype = self.x_column.dtype
            obj["gapOver"] = {"seconds" if dtype == "datetime" else "days" if dtype in CALENDAR_TYPES else
                              "value": exact(gap)}
        obj["columns"] = [c._identity_json() for c in self.columns]
        return obj


# --- sameAs: shared CSV checks (section 6.1) ----------------------------------


def _group_key(spec: ArraySpec) -> Any:
    if not isinstance(spec, Csv):
        return None
    return (spec.file, json.dumps(spec._identity_selection()["format"], sort_keys=True), spec.byte_range)


def _groups(part: Part, columns: Columns) -> dict[Any, list[tuple[str, str, ArraySpec]]]:
    """A part's CSV arrays that share a file, format and range, each group in
    order: data columns in column order, then status arrays."""
    ordered = [("arrays", name, part.arrays[name]) for name in columns.names()]
    ordered += [("status", name, part.status[name]) for name in columns.names() if name in (part.status or {})]
    groups: dict[Any, list[tuple[str, str, ArraySpec]]] = {}
    for kind, name, spec in ordered:
        key = _group_key(spec)
        if key is not None:
            groups.setdefault(key, []).append((kind, name, spec))
    return groups


def _check_groups(table: Table, part: Part, where: str) -> None:
    files: dict[Any, list[tuple[str, str, ArraySpec]]] = {}
    for members in _groups(part, table.columns).values():
        files.setdefault(_group_key(members[0][2])[:2], []).extend(members)
    for members in files.values():
        if len({member[2].check is None for member in members}) > 1:
            raise SpecError(f"{where}: arrays of one CSV file must all be checked, or none: "
                            f"{', '.join(f'{kind}[{name!r}]' for kind, name, _ in members)}")
    for members in _groups(part, table.columns).values():
        checks = {member[2].check for member in members}
        if len(checks) > 1:
            raise SpecError(f"{where}: arrays of one CSV file and range have different checks: "
                            f"{', '.join(f'{kind}[{name!r}]' for kind, name, _ in members)}")


def _part_to_json(table: Table, part: Part, base: Any, self_path: Any = None) -> dict[str, Any]:
    same: dict[tuple[str, str], dict[str, str]] = {}
    for members in _groups(part, table.columns).values():
        first_kind, first_name, first = members[0]
        if first.check is None:
            continue
        for kind, name, _ in members[1:]:
            same[(kind, name)] = {"kind": "sameAs", ("column" if first_kind == "arrays" else "status"): first_name}
    obj: dict[str, Any] = {}
    for kind in ("arrays", "status"):
        mapping = getattr(part, kind)
        if not mapping:
            continue
        out = {}
        for name, spec in mapping.items():
            entry = spec.to_json(base=base, self_path=self_path)
            if (kind, name) in same:
                entry["check"] = same[(kind, name)]
            out[name] = entry
        obj[kind] = out
    if part.row_count is not None:
        obj["rowCount"] = part.row_count
    return obj


def _part_from_json(obj: Any, table: dict[str, Any], base: Any, where: str, confine: bool | str = False,
                    self_path: Any = None) -> Part:
    _expect_object(obj, where, {"arrays", "status", "rowCount"})
    parsed: dict[tuple[str, str], ArraySpec] = {}
    pending: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    for kind in ("arrays", "status"):
        mapping = obj.get(kind)
        if mapping is None:
            continue
        if not isinstance(mapping, dict):
            raise SpecError(f"{where}: {kind} maps column names to arrays")
        for name, entry in mapping.items():
            check = entry.get("check") if isinstance(entry, dict) else None
            if isinstance(entry, dict) and entry.get("kind") == "range":
                if kind == "status":
                    raise SpecError(f"{where}: status[{name!r}] is a range; status codes are read from a file")
                parsed[(kind, name)] = Range.from_json(entry)
            elif isinstance(check, dict) and check.get("kind") == "sameAs":
                _expect_object(check, f"{where}, {kind}[{name!r}]'s sameAs", {"kind", "column", "status"})
                pending[(kind, name)] = (entry, check)
            else:
                parsed[(kind, name)] = array_from_json(entry, base=base, self_path=self_path, confine=confine)
    for (kind, name), (entry, check) in pending.items():
        named = [(k, check[k]) for k in ("column", "status") if check.get(k) is not None]
        if len(named) != 1 or not isinstance(named[0][1], str):
            raise SpecError(f"{where}, {kind}[{name!r}]: sameAs names one column or one status array")
        target_kind = "arrays" if named[0][0] == "column" else "status"
        target = None if (target_kind, named[0][1]) in pending else parsed.get((target_kind, named[0][1]))
        if target is None or target.check is None:
            raise SpecError(f"{where}, {kind}[{name!r}]: sameAs names {target_kind}[{named[0][1]!r}], which must be "
                            "an array of the same part carrying a blocks check (no chains)")
        # Checked through the array it names: confine="checked" does not hold it.
        spec = array_from_json({k: v for k, v in entry.items() if k != "check"}, base=base, self_path=self_path,
                               confine=confine is True)
        if not isinstance(spec, Csv) or not isinstance(target, Csv):
            raise SpecError(f"{where}, {kind}[{name!r}]: sameAs shares a check between CSV columns only")
        if _group_key(spec) != _group_key(target):
            raise SpecError(f"{where}, {kind}[{name!r}]: sameAs names an array of another file, format or range")
        parsed[(kind, name)] = replace(spec, check=target.check)
    # A full check that repeats an earlier one of its group is refused: the
    # later ones are written as sameAs.
    seen: dict[Any, tuple[str, str]] = {}
    for kind in ("arrays", "status"):
        for name in (obj.get(kind) or {}):
            spec = parsed[(kind, name)]
            key = _group_key(spec)
            if key is None or isinstance(spec, Range) or spec.check is None:
                continue
            if (kind, name) not in pending:
                if key in seen:
                    raise SpecError(f"{where}, {kind}[{name!r}] repeats the check of {seen[key][0]}"
                                    f"[{seen[key][1]!r}]: write it as sameAs")
                seen[key] = (kind, name)
    return Part(arrays={name: parsed[("arrays", name)] for name in (obj.get("arrays") or {})},
                status={name: parsed[("status", name)] for name in (obj.get("status") or {})} or None,
                row_count=_optional(obj, "rowCount", int, where))


# --- the recording ---------------------------------------------------------------


@dataclass(frozen=True)
class RecordingSpec:
    """How arrays make a recording (section 7): its tables, its images
    (section 18.2), what its status codes mean, and what describes it. It
    has at least one table or image."""

    id: str
    _: KW_ONLY
    tables: Iterable[Table] = ()
    title: str | None = None
    provenance: Mapping[str, Any] | None = None
    status_codes: Iterable[StatusCode] | None = None
    signatures: Iterable[Mapping[str, Any]] | None = None
    images: Iterable[Image] = ()

    def __post_init__(self) -> None:
        check_id(self.id, "a recording")
        if isinstance(self.tables, Table) or isinstance(self.images, Image):
            raise SpecError("tables and images are lists")
        tables = Tables(self.tables)
        if not all(isinstance(t, Table) for t in tables):
            raise SpecError("a recording's tables are each an ss.Table")
        images = Images(self.images)
        if not all(isinstance(i, Image) for i in images):
            raise SpecError("a recording's images are each an ss.Image")
        if not tables and not images:
            raise SpecError("a recording has at least one table or image")
        object.__setattr__(self, "tables", tables)
        object.__setattr__(self, "images", images)
        names = [t.name for t in tables]
        if len(set(names)) != len(names):
            raise SpecError("two tables have one name")
        columns = [c.name for t in tables for c in t.columns]
        repeated = sorted(n for n, count in Counter(columns).items() if count > 1)
        if repeated:
            raise SpecError(f"column names are unique across a recording: {', '.join(map(repr, repeated))} is in two "
                            "tables")
        taken = set(names) | set(columns)
        image_counts = Counter(images.names())
        for name, count in image_counts.items():
            if name in taken or count > 1:
                raise SpecError(f"image {name!r}: an image's name is unique among the recording's table, column and "
                                "image names")
        for image in images:
            for key, array in image.arrays():
                if isinstance(array.file, FilePattern):
                    raise SpecError(f"image {image.name!r}, {key} names a file pattern ({array.file}): an image is "
                                    "read from one file, and templates make tables only")
        if self.status_codes is not None:
            codes = tuple(self.status_codes)
            if not all(isinstance(c, StatusCode) for c in codes):
                raise SpecError("status_codes are ss.StatusCode")
            numbers = [c.code for c in codes]
            if len(set(numbers)) != len(numbers):
                raise SpecError("two status codes have one number")
            if sum(c.meaning == "absent" for c in codes) > _MAX_ABSENT:
                raise SpecError(f"at most {_MAX_ABSENT} status codes mean absent")
            object.__setattr__(self, "status_codes", codes)
        for table in tables:
            for number, part in enumerate(table.parts):
                where = f"table {table.name!r}, part {number}"
                for kind, name, array in part.all_arrays():
                    if isinstance(array.file, FilePattern):
                        raise SpecError(f"{where}, {kind}[{name!r}] names a file pattern ({array.file}), which only "
                                        "a template holds: scan the template for a spec")
                if part.status and self.status_codes is None:
                    raise SpecError(f"{where} gives status, so the recording lists what its codes mean "
                                    "(status_codes, such as ss.VALID_ABSENT)")
                _check_groups(table, part, where)
        for name in ("title",):
            if getattr(self, name) is not None and not isinstance(getattr(self, name), str):
                raise SpecError(f"a recording's {name} is text")
        if self.provenance is not None and not isinstance(self.provenance, Mapping):
            raise SpecError("a recording's provenance is a JSON object")
        if self.signatures is not None:
            signatures = tuple(self.signatures)
            if not all(isinstance(s, Mapping) for s in signatures):
                raise SpecError("a recording's signatures are JSON objects")
            object.__setattr__(self, "signatures", signatures)
        # Text valid Unicode, provenance and signatures JSON without floats:
        # what save() and the digests need (section 4.1). Tables, columns,
        # status codes and arrays check their own.
        _all_safe({"id": self.id, "title": self.title, "provenance": self.provenance,
                   "signatures": self.signatures}, "recording")

    # -- finding

    def table_of(self, *columns: str) -> Table:
        """The one table holding every column named (column names are
        unique); a `SpecError` naming the tables when they are in more than
        one, and `KeyError` for a column the recording does not have."""
        try:
            tables = self.__dict__["_table_of"]
        except KeyError:
            tables = {c.name: table for table in self.tables for c in table.columns}
            self.__dict__["_table_of"] = tables  # made once: the spec is frozen
        if not columns:
            raise TypeError("table_of names at least one column")
        found: dict[str, list[str]] = {}
        for column in columns:
            found.setdefault(tables[column].name, []).append(column)
        if len(found) > 1:
            said = "; ".join(f"table {t!r} has {', '.join(map(repr, c))}" for t, c in found.items())
            raise SpecError(f"the columns are in more than one table: {said}")
        return tables[columns[0]]

    def column(self, name: str) -> Column:
        return self.table_of(name).columns[name]

    # -- JSON

    def to_json(self, *, base: str | os.PathLike[str] | None = None,
                self_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
        """The JSON form, paths relative to `base` where they can be; the
        file `self_path` (the one the JSON is stored in) as `{"kind": "self"}`."""
        obj: dict[str, Any] = {"seriessource": VERSION, "kind": "recording", "id": self.id}
        if self.title is not None:
            obj["title"] = self.title
        if self.provenance is not None:
            obj["provenance"] = dict(self.provenance)
        if self.status_codes is not None:
            obj["statusCodes"] = [c.to_json() for c in self.status_codes]
        obj["tables"] = [t.to_json(base=base, self_path=self_path) for t in self.tables]
        if self.images:
            obj["images"] = [i.to_json(base=base, self_path=self_path) for i in self.images]
        if self.signatures is not None:
            obj["signatures"] = [dict(s) for s in self.signatures]
        return obj

    @classmethod
    def from_json(cls, obj: Any, *, base: str | os.PathLike[str] | None = None,
                  confine: bool | str = False, self_path: str | os.PathLike[str] | None = None) -> "RecordingSpec":
        """Reads the JSON form; relative paths are taken from `base`, and
        `{"kind": "self"}` is `self_path`, the file holding the JSON. With
        `confine` (see `load`), every file lies within `base`."""
        _expect_object(obj, "a recording", {"seriessource", "kind", "id", "title", "provenance", "statusCodes",
                                            "tables", "images", "signatures"})
        if obj.get("seriessource") != VERSION:
            raise SpecError(f"this reads seriessource {VERSION} documents, not {obj.get('seriessource')!r}")
        if obj.get("kind") != "recording":
            raise SpecError(f"a recording's kind is 'recording', not {obj.get('kind')!r}")
        codes = obj.get("statusCodes")
        tables = []
        for entry in _optional(obj, "tables", list, "recording") or []:
            _expect_object(entry, "a table", {"name", "x", "gapOver", "columns", "parts", "firstPosition"})
            name = _required(entry, "name", str, "table")
            where = f"table {name!r}"
            parts = [_part_from_json(p, entry, base, f"{where}, part {n}", confine, self_path)
                     for n, p in enumerate(_optional(entry, "parts", list, where) or [])]
            tables.append(Table(name, columns=[Column.from_json(c) for c in _required(entry, "columns", list, where)],
                                parts=parts, x=_optional(entry, "x", str, where), gap_over=_optional(entry, "gapOver", str, where),
                                first_position=_optional(entry, "firstPosition", int, where)))
        images = [Image.from_json(i, base=base, self_path=self_path, confine=confine)
                  for i in _optional(obj, "images", list, "recording") or []]
        return cls(_required(obj, "id", str, "recording"), tables=tables, title=_optional(obj, "title", str, "recording"),
                   provenance=_optional(obj, "provenance", dict, "recording"),
                   status_codes=None if codes is None else [StatusCode.from_json(c) for c in _required(obj, "statusCodes", list,
                                                                                            "recording")],
                   signatures=_optional(obj, "signatures", list, "recording"), images=images)

    def save(self, path: str | os.PathLike[str], *, overwrite: bool = False) -> None:
        """Writes the JSON form, paths relative to its folder, in one step.
        A file already at `path` is a FileExistsError unless `overwrite`."""
        path = os.path.abspath(os.fspath(path))
        require_extension(path, "recording", "a RecordingSpec")
        refuse_existing(path, overwrite)
        write_json_atomic(path, self.to_json(base=os.path.dirname(path)))

    # -- identity (section 7.5)

    def _identity_json(self) -> dict[str, Any]:
        """The object `dataSha256` hashes."""
        obj: dict[str, Any] = {}
        if self.status_codes is not None:
            obj["statusCodes"] = [{"code": c.code, "meaning": c.meaning}
                                  for c in sorted(self.status_codes, key=lambda c: c.code)]
        tables = []
        for table in sorted(self.tables, key=lambda t: t.name):
            parts = []
            for number, part in enumerate(table.parts):
                entry: dict[str, Any] = {"arrays": {name: table.array_identity(number, "arrays", name)
                                                    for name in part.arrays}}
                if part.status:
                    entry["status"] = {name: table.array_identity(number, "status", name) for name in part.status}
                parts.append(entry)
            tables.append({**table._identity_json(), "parts": parts})
        obj["tables"] = tables
        if self.images:
            obj["images"] = [image._identity_json() for image in sorted(self.images, key=lambda i: i.name)]
        return obj

    def data_sha256(self) -> str:
        """`dataSha256`, as hex: what the recording's values are, never where
        they are."""
        return digest(self._identity_json())

    def urls(self) -> "list[Url]":
        """Every `url` file its arrays read, once each, in order: each with
        its `size_bytes`, `host` and `downloaded()`, for a consent dialog
        and `ss.downloads.fetch` (section 5.5)."""
        found: dict[Url, None] = {}
        for _where, array in self._every_array():
            found.update(dict.fromkeys(array.urls()))
        return list(found)

    def files(self) -> list[str]:
        """Every local file its arrays read, as absolute paths, once each, in
        order (tables, parts, then `Part.all_arrays()`; then images, each
        its values and its axes' stored coordinates): the keys
        `relocated` takes. `url` files are `urls()`. The file a spec is
        stored in (`{"kind": "self"}`) is a local file like any other once
        the spec is loaded from it; a spec holding `ss.SELF` not yet given
        its file raises SpecError, since where it is is not known."""
        found: dict[str, None] = {}
        for where, array in self._every_array():
            if isinstance(array.file, SelfFile):
                raise SpecError(f"{where} names the file holding the spec, which is not known here: load it from "
                                "that file")
            if isinstance(array.file, Path):
                found[array.file.path] = None
        return list(found)

    def relocated(self, mapping: Mapping[str | os.PathLike[str], str | os.PathLike[str] | Url]) -> "RecordingSpec":
        """The same spec with each local file whose path is a key of
        `mapping` moved to its value: another path (relative paths taken
        from the current folder), or an `ss.Url` it is published at
        (`ss.Url.of_file(url, path)`); checks, extents and everything else
        unchanged, so its `dataSha256` is too. A key that is not one of
        `files()` raises SpecError."""
        moves = {os.path.abspath(os.fspath(old)): new if isinstance(new, Url) else Path(new)
                 for old, new in mapping.items()}
        unknown = sorted(set(moves) - set(self.files()))
        if unknown:
            raise SpecError(f"{', '.join(unknown)}: not a file this spec reads, so it cannot be moved")

        def moved(array: ArraySpec) -> ArraySpec:
            if isinstance(array.file, Path) and array.file.path in moves:
                return replace(array, file=moves[array.file.path])
            return array

        return self._with_arrays(moved)

    def _arrays(self) -> Iterator[tuple[Table, int, str, str, ArraySpec]]:
        """(table, part number, kind, column, array) for every array."""
        for table in self.tables:
            for number, part in enumerate(table.parts):
                for kind, name, array in part.all_arrays():
                    yield table, number, kind, name, array

    def _every_array(self) -> Iterator[tuple[str, Any]]:
        """(where, level-1 spec) for every array read from a file: the
        tables' (`ArraySpec`s), then the images' (`Array2D`s and their axes'
        `ArraySpec`s)."""
        for table, number, kind, name, array in self._arrays():
            yield f"table {table.name!r}, part {number}, {kind}[{name!r}]", array
        for image in self.images:
            for key, array in image.arrays():
                yield f"image {image.name!r}, {key}", array

    def _with_arrays(self, change: Callable[[Any], Any]) -> "RecordingSpec":
        """The same spec with `change` applied to every array read from a
        file (an `ArraySpec` or an image's `Array2D`)."""
        tables = []
        for table in self.tables:
            parts = [replace(part, arrays={n: change(a) if isinstance(a, ArraySpec) else a
                                           for n, a in part.arrays.items()},
                             status={n: change(a) for n, a in part.status.items()} if part.status else None)
                     for part in table.parts]
            tables.append(replace(table, parts=parts))
        return replace(self, tables=tables, images=[image.changed(change) for image in self.images])

    def _content_json(self) -> dict[str, Any]:
        """The object `contentSha256` hashes: the spec as saved, without its
        signatures and without any array's `file` (checks, extents and
        selections kept), so it survives moving the files, bundling them,
        and a `url` becoming a `path`."""
        obj = self.to_json()
        obj.pop("signatures", None)
        for table in obj["tables"]:
            for part in table["parts"]:
                for kind in ("arrays", "status"):
                    for entry in part.get(kind, {}).values():
                        entry.pop("file", None)  # a range has none
        for image in obj.get("images", []):
            image["values"].pop("file")
            for key in ("rowAxis", "columnAxis"):
                for coordinates in ("centres", "edges"):
                    image.get(key, {}).get(coordinates, {}).pop("file", None)  # a range has none
        return obj

    def content_sha256(self) -> str:
        """`contentSha256`: everything the spec says but where its files
        are: what a signature covers."""
        return digest(self._content_json())

    def signing_digest(self) -> bytes:
        """The 32 bytes a signature signs: SHA-256 of
        b"seriessource-signature-v1\\0" and `contentSha256`'s 32 bytes, so a
        signature over a spec is never one over anything else. Every array
        needs block checks and an extent, so the signature covers the data."""
        self.require_checked("a signed spec has block checks on every array")
        return hashlib.sha256(SIGNATURE_DOMAIN + bytes.fromhex(self.content_sha256())).digest()

    @property
    def is_checked(self) -> bool:
        """Whether every array, of its tables and images, has block checks
        and an extent (what `checked()` gives): `require_checked` without
        raising."""
        return all(array.check is not None and array._has_extent() for _, array in self._every_array())

    def require_checked(self, why: str) -> None:
        """Every array has block checks (and an extent), or SpecError."""
        for where, array in self._every_array():
            if array.check is None or not array._has_extent():
                raise SpecError(f"{why}: {where} has none; use spec.checked()")

    # -- changing

    def renamed(self, names: Mapping[str, str]) -> "RecordingSpec":
        """The same spec with columns renamed everywhere: columns, arrays,
        status and x."""
        existing = {c.name for t in self.tables for c in t.columns}
        unknown = [old for old in names if old not in existing]
        if unknown:
            raise SpecError(f"no column is called {', '.join(map(repr, unknown))}")

        def new(name: str) -> str:
            return names.get(name, name)

        tables = []
        for table in self.tables:
            parts = [replace(part, arrays={new(k): v for k, v in part.arrays.items()},
                             status={new(k): v for k, v in part.status.items()} if part.status else None)
                     for part in table.parts]
            tables.append(replace(table, x=None if table.x is None else new(table.x),
                                  columns=[replace(c, name=new(c.name)) for c in table.columns], parts=parts))
        return replace(self, tables=tables)

    def checked(self) -> "RecordingSpec":
        """The same spec with block checks on every array and `rowCount` on
        every part, reading each file once (each CSV once, however many of
        its columns are used). A spec already checked is verified."""
        tables = []
        for table in self.tables:
            parts = []
            for number, part in enumerate(table.parts):
                done: dict[tuple[str, str], ArraySpec] = {}
                for members in _groups(part, table.columns).values():
                    first = members[0][2].checked()
                    for kind, name, spec in members:
                        done[(kind, name)] = first if spec is members[0][2] else replace(
                            spec, byte_range=first.byte_range, check=first.check)
                for kind, name, spec in part.all_arrays():
                    if (kind, name) not in done:
                        done[(kind, name)] = spec.checked()
                # A binary array's stored type must suit its column (7.1): opening it
                # at that type checks, without reading values. A CSV's cells are
                # text, checked as they are read.
                for (kind, name), spec in done.items():
                    if not isinstance(spec, Csv):
                        dtype, nullable = _open_type(table, name, kind)
                        with spec.open(dtype, nullable=nullable):
                            pass
                count = _count_of(done, f"table {table.name!r}, part {number}") if done else part.row_count
                if part.row_count is not None and part.row_count != count:
                    raise SourceChangedError(f"table {table.name!r}, part {number} has {count} rows, not the "
                                             f"{part.row_count} its rowCount says")
                parts.append(replace(part, arrays={n: done.get(("arrays", n), a) for n, a in part.arrays.items()},
                                     status={n: done[("status", n)] for n in part.status} if part.status else None,
                                     row_count=count))
            tables.append(replace(table, parts=parts))
        images = [_checked_image(image) for image in self.images]
        return replace(self, tables=tables, images=images)

    def verify(self, progress: Callable[[int, int], None] | None = None) -> None:
        """Reads every block of every array and checks it, and every value
        as reading does (types, categories, status codes, the order of x),
        raising on the first mismatch: so an edit is found before
        anything is drawn. Every array needs block checks. `progress(done,
        total)` is called as it goes, in rows read, each array's counted:
        a part of 10 rows and 3 arrays is 30; an image counts its values
        and its axes' stored coordinates."""
        from .reading import Recording

        self.require_checked("verify() reads block checks")
        with Recording(self) as recording:
            # Every part's count, and range parts checked not to overlap.
            parts = [(table, [(p.number, p.row_count) for p in table.parts()]) for table in recording.tables]
        total = sum(count * len(list(table.table.parts[number].all_arrays()))
                    for table, found in parts for number, count in found)
        total += sum(image.values.check.end_row + sum(axis._stored_length() or 0 for _, axis in image.axes())
                     for image in self.images)
        done = 0
        if progress is not None:
            progress(done, total)
        for table, found in parts:
            for number, count in found:
                # One part's readers open at a time (and the part before's
                # last row, for the order of times).
                with Recording(self) as reading:
                    reader = reading.tables[table.name]
                    for kind, name, _ in table.table.parts[number].all_arrays():
                        source = reader._source(number, kind, name)
                        for start in range(0, count, BLOCK_ROWS):
                            end = min(start + BLOCK_ROWS, count)
                            source.read(start, end)
                            done += end - start
                            if progress is not None:
                                progress(done, total)
        for image in self.images:
            with Recording(self) as reading:
                reader = reading.images[image.name]
                rows, columns = reader.shape
                step = max(1, BLOCK_ROWS // columns)
                for start in range(0, rows, step):
                    end = min(start + step, rows)
                    reader.read(rows=slice(start, end))
                    done += (end - start) * columns
                    if progress is not None:
                        progress(done, total)
                for _, axis in (("rowAxis", reader.row_axis), ("columnAxis", reader.column_axis)):
                    if axis.axis.stored_as is not None:
                        axis.centres()
                        done += axis.axis._stored_length() or 0
                        if progress is not None:
                            progress(done, total)

    def open(self) -> "Any":
        """A `Recording` to read it: no file is opened until it is read."""
        from .reading import Recording

        return Recording(self)

    def after(self, previous: "RecordingSpec") -> "RecordingSpec":
        """The rows of this spec past `previous`, by position (section 10)."""
        from .after import after

        return after(self, previous)


def _checked_image(image: Image) -> Image:
    """An image with block checks on its values and its axes' stored
    coordinates, each of the length its cells need (section 18.2)."""
    values = image.values.checked()
    with values.open(image._open_type):  # its stored type suits its dtype (7.1)
        pass
    done = {id(image.values): values}
    for key, axis in image.axes():
        if isinstance(axis.coordinates, ArraySpec):
            array = axis.coordinates.checked()
            with array.open(axis.dtype):  # its stored type suits the axis's
                pass
            count = values.shape[0] if key == "rowAxis" else values.shape[1]
            check_length(axis, array.rows[1] - array.rows[0], count, f"image {image.name!r}, {key}",
                         SourceChangedError)
            done[id(axis.coordinates)] = array
    return image.changed(lambda array: done[id(array)])


def _open_type(table: Table, name: str, kind: str) -> tuple[str, bool]:
    if kind == "status":
        return "integer", False
    dtype, nullable = table.columns[name]._open_type()
    return dtype, nullable


def _count_of(arrays: Mapping[tuple[str, str], ArraySpec], where: str) -> int:
    """Rows of checked arrays, which must agree."""
    counts = {}
    for (kind, name), spec in arrays.items():
        if isinstance(spec, Csv):
            with spec.open() as reader:
                counts[f"{kind}[{name!r}]"] = reader.length
        else:
            counts[f"{kind}[{name!r}]"] = spec.rows[1] - spec.rows[0]
    if len(set(counts.values())) > 1:
        raise SourceChangedError(f"{where}: its arrays have different numbers of rows: " +
                                 ", ".join(f"{n} {c}" for n, c in counts.items()))
    return next(iter(counts.values())) if counts else 0


def load(path: str | os.PathLike[str], *, confine: bool | str = False) -> "RecordingSpec":
    """The `RecordingSpec` a file holds, paths taken from its folder: a saved
    spec (`.ssrec`); a follower's state file (`.ssfollow`), whose spec it
    gives (section 11.1); or an HDF5 file (`.h5`, `.hdf5`) holding its own
    spec, written by `RecordingWriter` (section 12.1). A template is loaded
    with `load_template`.

    `confine=True`, for a document from someone else, keeps every file it
    names within its folder: an absolute path, a network path, a scheme
    other than a `url` file, or ".." leading out of the folder is a
    SpecError now; a link leading out, or a file that is not a regular file
    (a FIFO, a device), is a SpecError when the file is opened. The spec
    stays confined when changed or scanned. `confine="checked"` lets an
    array with block checks name a file anywhere."""
    check_confine(confine)
    path = os.path.abspath(os.fspath(path))
    if os.path.splitext(path)[1].lower() in (".h5", ".hdf5"):
        return _load_hdf5(path, confine)
    kind, obj = _document(path)
    if kind == "template":
        raise SpecError(f"{path} is a template: load it with ss.load_template")
    if kind == "followerState":
        from .templates import _state_spec

        return _state_spec(obj, path, confine)
    return RecordingSpec.from_json(obj, base=os.path.dirname(path), confine=confine)


def load_template(path: str | os.PathLike[str], *, confine: bool | str = False) -> "RecordingSpecTemplate":
    """The template a `.sstemplate` file holds, paths taken from its folder;
    `confine` as `load`'s."""
    from .templates import RecordingSpecTemplate

    check_confine(confine)
    path = os.path.abspath(os.fspath(path))
    kind, obj = _document(path)
    if kind != "template":
        raise SpecError(f"{path} is not a template ({EXTENSIONS['template']}): load it with ss.load")
    return RecordingSpecTemplate.from_json(obj, base=os.path.dirname(path), confine=confine)


def _document(path: str) -> tuple[str, Any]:
    """A seriessource document's kind and JSON, which must agree with its name."""
    named = document_kind(path)  # before opening: a name that is not ours explodes at once
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError as error:
        from .arrays import _os_error

        raise _os_error(path, error, "read") from error
    obj = read_json(data, path)
    kind = obj.get("kind") if isinstance(obj, dict) else None
    if kind != named:
        raise SpecError(f"{path} is named as a {named} ({EXTENSIONS[named]}) but holds "
                        + (f"a {kind}" if isinstance(kind, str) else "no seriessource document"))
    return kind, obj


def _load_hdf5(path: str, confine: bool | str) -> "RecordingSpec":
    """The spec an HDF5 file holds as its dataset `/seriessource.json`."""
    from .arrays import _h5py, _os_error

    h5py = _h5py()
    try:
        with open(path, "rb"):  # a plain error for a file that is not there or cannot be read
            pass
        with h5py.File(path, "r") as handle:
            dataset = handle.get("seriessource.json")
            if not isinstance(dataset, h5py.Dataset) or dataset.shape != ():
                raise SpecError(f"{path} holds no seriessource spec (/seriessource.json): it was not written by "
                                "ss.RecordingWriter; describe it with ss.from_hdf5")
            text = dataset[()]
    except OSError as error:
        if isinstance(error, (FileNotFoundError, PermissionError, IsADirectoryError)):
            raise _os_error(path, error, "read") from error
        raise SpecError(f"{path} is not an HDF5 file: {error}") from None
    obj = read_json(text, f"{path}'s /seriessource.json")
    return RecordingSpec.from_json(obj, base=os.path.dirname(path), confine=confine, self_path=path)


__all__ = ["Column", "Columns", "Part", "RecordingSpec", "StatusCode", "Table", "VALID_ABSENT", "load"]
