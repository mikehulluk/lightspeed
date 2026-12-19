"""Making specs from files: one helper per kind (doc/seriessource.md, 7.7).

Each describes a file as it is and writes nothing: it reads only what names
and types the columns (an HDF5 file's datasets, a .npy header, a CSV's
header line), never values.
"""

from __future__ import annotations

import os
import re
from fractions import Fraction
from dataclasses import replace
from typing import Any, Iterable, Mapping

import numpy as np

from .arrays import ArraySpec, Hdf5, Npy, Raw, _h5py, _os_error, _plain_int
from .csvarrays import Csv, CsvFormat, read_header
from .errors import SpecError
from .recordings import VALID_ABSENT, Column, Part, RecordingSpec, StatusCode, Table
from .ranges import (
    CALENDAR_TYPES,
    SECONDS,
    Range,
    _MOMENT,
    _duration_seconds,
    exact,
    parse_calendar_step,
    parse_duration,
)


def _numpy_type(dtype: np.dtype, where: str) -> str:
    """A column type for a binary array (section 7.7)."""
    if dtype.kind == "f" and dtype.itemsize in (4, 8):
        return "double"
    if dtype.kind == "i":
        return "integer"
    if dtype.kind == "u":
        return "natural"
    if dtype.kind == "b":
        return "boolean"
    raise SpecError(f"{where} holds {dtype} values, which no column type reads: give a float32, float64, integer or "
                    "boolean array")


_ZONE_WITHOUT_CALENDAR = ("time_zone says where a calendar day begins: give it with a calendar step (\"1 day\") or "
                          "a calendar x column")


def _calendar_kind(step: Any) -> str | None:
    """The period kind of a calendar step ("1 day", "3 month"), else None."""
    try:
        return parse_calendar_step(step, "step")[1]
    except SpecError:
        return None


def _range_column(x: Range, name: str | None = None, time_zone: str | None = None) -> tuple[Column, Range]:
    """The x column an evenly spaced range makes, and the range as that
    column reads it. A calendar step ("1 day", "1 month") makes a column of
    dates (days) or calendar periods; a moment start a `datetime` column; a
    duration step from an elapsed start ("0 s", "5 ms") a `double` column in
    the start's unit. `name` names it; by default the period ("day",
    "month") of a calendar step, else "time"."""
    kind = _calendar_kind(x.step)
    if kind is not None:
        return Column(name or kind, "date" if kind == "day" else "calendarPeriod", time_zone=time_zone), x
    if time_zone is not None:
        raise SpecError(_ZONE_WITHOUT_CALENDAR)
    name = name or "time"
    if _MOMENT.match(x.start):
        return Column(name, "datetime"), x
    seconds = parse_duration(x.step, "step")
    try:
        elapsed = parse_duration(x.start, "start")
    except SpecError:
        raise SpecError(f"a range whose step is a duration ({x.step!r}) starts at a moment "
                        f"(\"2026-12-18T09:00:00Z\") or an elapsed time (\"0 s\"), not {x.start!r}") from None
    unit = x.start.split(" ")[1]
    return (Column(name, "double", unit=unit),
            Range(elapsed / SECONDS[unit], seconds / SECONDS[unit], start_row=x.start_row))


def x_range(step: Any, start: Any, *, column: Column | None = None, name: str | None = None,
            time_zone: str | None = None) -> tuple[Column, Range]:
    """The x column and range of evenly spaced rows, `step=` and `start=`:
    the one rule of the helpers and the writer (section 7.7).

    `column`, when the x column is declared, is that column, and the range
    is read as it: for a number column in a time unit, `step` and `start`
    may be durations ("1 ms", a timedelta; `start` default 0), turned into
    its unit; otherwise they are its values, as `ss.Range` takes them.

    Otherwise a column is made, named `name` (by default the period of a
    calendar step, else "time"): `step` is a calendar step, whose `start`
    is the first period; or a duration, whose `start` is a moment, or an
    elapsed time (default "0 s") that makes a `double` column in its unit.
    A plain number is refused: declare the x column, which gives its unit."""
    if column is not None:
        if time_zone is not None:
            raise SpecError("time_zone is the x column's: give it on its ss.Column")
        unit = column.unit if column.dtype in ("double", "integer", "natural") else None
        if unit in SECONDS:
            step_s = _seconds_of(step, "step")
            start_s = Fraction(0) if start is None else _seconds_of(start, "start")
            if step_s is not None:
                step = step_s / SECONDS[unit]
            if start_s is not None:
                start = start_s / SECONDS[unit]
        if start is None:
            raise SpecError(f"step= gives evenly spaced rows of column {column.name!r}: give start= too, its first "
                            "x")
        return column, Range(start, step)
    if _calendar_kind(step) is not None:
        if start is None:
            raise SpecError(f"a calendar step ({step!r}) needs a start: the first period, such as \"2024-03-30\"")
    elif time_zone is not None:
        raise SpecError(_ZONE_WITHOUT_CALENDAR)
    else:
        if _duration_seconds(step, "step") is None:
            try:
                parse_duration(step, "step")
            except SpecError:
                raise SpecError(f"step is a duration (\"1 ms\", a timedelta) or a calendar step (\"1 day\"), not "
                                f"{step!r}; for evenly spaced numbers of another kind, declare the x column (an "
                                "ss.Column with its unit)") from None
        elapsed = _duration_seconds(start, "start")
        if start is None:
            start = "0 s"
        elif elapsed is not None:
            start = f"{exact(elapsed)} s"
    return _range_column(Range(start, step), name, time_zone)


def _seconds_of(value: Any, what: str) -> Fraction | None:
    """A duration (text or a timedelta) as seconds; None for anything else."""
    seconds = _duration_seconds(value, what)
    if seconds is not None:
        return seconds
    if isinstance(value, str) and " " in value:
        return parse_duration(value, what)
    return None


def _build(source: str, found: list[tuple[str, ArraySpec, str]], status_found: Mapping[str, ArraySpec], *,
           id: str | None, table: str, x: str | None, step: Any, start: Any, origin: Any, time_zone: str | None,
           columns: Iterable[Column] | None, codes: Iterable[StatusCode] | None) -> RecordingSpec:
    names = [name for name, _, _ in found]
    declared: dict[str, Column] = {}
    for column in columns or ():
        if not isinstance(column, Column):
            raise SpecError(f"columns= lists ss.Column, not {type(column).__name__}")
        if column.name in declared:
            raise SpecError(f"columns= describes {column.name!r} twice")
        declared[column.name] = column
    added = None  # the name of the x column a step adds
    if step is not None:
        if x is not None and x in names:
            raise SpecError(f"x= names {x!r}, a column of {source} that holds x values, and step= gives evenly "
                            "spaced rows: give one")
        added = x
    elif x is not None and x not in names:
        raise SpecError(f"x= names {x!r}, which is not a column of {source}; its columns are "
                        f"{', '.join(map(repr, names))}")
    for what, keys in (("columns", declared), ("status", status_found)):
        unknown = [key for key in keys if key not in names and not (what == "columns" and step is not None
                                                                    and key == (added or _default_name(step)))]
        if unknown:
            raise SpecError(f"{what}= names {', '.join(map(repr, unknown))}, which is not a column of {source}; its "
                            f"columns are {', '.join(map(repr, names))}")
    if step is None and start is not None:
        raise SpecError("start= is the first x of evenly spaced rows: give it with step=")
    if origin is not None and (x is None or step is not None):
        raise SpecError("origin= is the moment an x column of numbers counts from: give it with x=")
    made = [declared.get(name) or Column(name, inferred) for name, _, inferred in found]
    arrays = {name: spec for name, spec, _ in found}
    if origin is not None:
        column = made[names.index(x)]
        if column.unit not in SECONDS or column.dtype not in ("double", "integer", "natural"):
            raise SpecError(f"origin= makes the x column {x!r} datetimes counted in its unit from a moment: describe "
                            f"it as a number in a time unit ({', '.join(SECONDS)}), such as "
                            f"ss.Column({x!r}, \"double\", unit=\"s\") in columns=")
        arrays[x] = replace(arrays[x], unit=column.unit, origin=origin)
        made[names.index(x)] = replace(column, dtype="datetime", unit=None)
    if time_zone is not None and step is None:
        if x is None:
            raise SpecError("time_zone says where a calendar day begins: give it with a calendar x")
        column = made[names.index(x)]
        if column.dtype not in CALENDAR_TYPES:
            raise SpecError(f"time_zone says where a calendar day begins: the x column {x!r} is {column.dtype}; "
                            f"describe it as a date or calendarPeriod in columns=")
        if column.time_zone is not None:
            raise SpecError(f"time_zone is given twice for {x!r}: on its ss.Column and as time_zone=")
        made[names.index(x)] = replace(column, time_zone=time_zone)
    if step is not None:
        name = added or _default_name(step)
        column, rows = x_range(step, start, column=declared.get(name), name=name, time_zone=time_zone)
        if column.name in names:
            raise SpecError(f"the x column step= adds is called {column.name!r}, and {source} already has a column "
                            f"called {column.name!r}: name the x column with x=, or rename the other (a map of "
                            "names)")
        made.insert(0, column)
        arrays = {column.name: rows, **arrays}
        x = column.name
    part = Part(arrays=arrays, status=dict(status_found) or None)
    if codes is not None and not status_found:
        raise SpecError("codes= says what status codes mean: give it with status=")
    status_codes = (tuple(codes) if codes is not None else VALID_ABSENT) if status_found else None
    return RecordingSpec(_default_id(source) if id is None else id,
                         tables=[Table(table, columns=made, parts=[part], x=x)], status_codes=status_codes)


def _default_name(step: Any) -> str:
    """The x column's name a step makes when x= does not name it: the
    period of a calendar step, else "time"."""
    return _calendar_kind(step) or "time"


def _default_id(source: str) -> str:
    """The file's name without its extension, made a valid id: characters
    an id may not hold become "_", and it begins with a letter or digit."""
    stem = os.path.splitext(os.path.basename(source))[0]
    made = re.sub(r"^[^A-Za-z0-9]+", "", re.sub(r"[^A-Za-z0-9._-]+", "_", stem))
    return made or "recording"


def from_hdf5(path: str | os.PathLike[str], datasets: str | Iterable[str] | Mapping[str, str | tuple[str, int]], *,
              table: str = "t", columns: Iterable[Column] | None = None, status: Mapping[str, str | tuple[str, int]] | None = None,
              x: str | None = None, origin: Any = None, step: Any = None, start: Any = None,
              time_zone: str | None = None, codes: Iterable[StatusCode] | None = None,
              id: str | None = None) -> RecordingSpec:
    """A spec of HDF5 datasets, one column each, named by their last name
    (`/force` is `force`), or by the keys of a map {"x": "/a/x"}; a map's
    value `("/m", 2)` is column 2 of a 2-D dataset. Each column's type is
    what its dataset holds, unless `columns=` describes it (an `ss.Column`
    of that name: its type, unit, label, categories...). `status` maps a
    column to the dataset of its status codes, or `(dataset, column)` for
    a column of a 2-D one. x is a column (`x=`; numbers
    counted from `origin=` in its unit are datetimes), or evenly spaced rows
    (`step=`, `start=`, section 7.7), or none. `table` names the table."""
    h5py = _h5py()
    path = os.path.abspath(os.fspath(path))
    if isinstance(datasets, str):
        datasets = [datasets]
    if isinstance(datasets, Mapping):
        named = dict(datasets)
    else:
        named = {}
        for dataset in datasets:
            name = dataset.rstrip("/").rsplit("/", 1)[-1]
            if name in named:
                raise SpecError(f"{named[name]} and {dataset} are both called {name!r}: give a map, "
                                "{\"x\": \"/a/x\", \"y\": \"/b/x\"}")
            named[name] = dataset
    try:
        handle = h5py.File(path, "r")
    except OSError as error:
        raise _os_error(path, error, "opened") from error
    found = []
    with handle:
        for name, selected in named.items():
            dataset, column = selected if isinstance(selected, tuple) else (selected, None)
            if not isinstance(dataset, str) or not (column is None or _plain_int(column)):
                raise SpecError(f"column {name!r}: a dataset is its path, or (path, column) for a column of a 2-D "
                                f"dataset, not {selected!r}")
            if dataset not in handle or not isinstance(handle[dataset], h5py.Dataset):
                raise SpecError(f"{path} has no dataset {dataset}")
            found_dataset = handle[dataset]
            dtype = found_dataset.dtype
            where = f"{path}{dataset if dataset.startswith('/') else '/' + dataset}"
            if column is None and found_dataset.ndim != 1:
                raise SpecError(f"{where} is {found_dataset.ndim}-D: name a column of it, {{{name!r}: "
                                f"({dataset!r}, 0)}}")
            if column is not None and (found_dataset.ndim != 2 or not 0 <= column < found_dataset.shape[1]):
                raise SpecError(f"{where} is {found_dataset.ndim}-D of shape {found_dataset.shape}, which has no "
                                f"column {column}")
            if h5py.check_enum_dtype(dtype) is not None:
                raise SpecError(f"{where} is an enum, which is not read yet: store it as integers and describe it "
                                "as a category column (section 7.1)")
            if h5py.check_string_dtype(dtype) is not None:
                inferred = "text"
            else:
                inferred = _numpy_type(dtype, where)
            found.append((name, Hdf5(path, dataset, column=None if column is None else int(column)), inferred))
        status_found = {}
        for name, selected in (status or {}).items():
            dataset, column = selected if isinstance(selected, tuple) else (selected, None)
            if not isinstance(dataset, str) or not (column is None or _plain_int(column)):
                raise SpecError(f"the status of {name!r}: a dataset is its path, or (path, column) for a column of "
                                f"a 2-D dataset, not {selected!r}")
            if dataset not in handle or not isinstance(handle[dataset], h5py.Dataset):
                raise SpecError(f"{path} has no dataset {dataset} (the status of {name!r})")
            found_dataset = handle[dataset]
            if column is None and found_dataset.ndim != 1:
                raise SpecError(f"{path}{dataset} is {found_dataset.ndim}-D (the status of {name!r}); status "
                                f"codes are a 1-D dataset, or name a column of it, ({dataset!r}, 0)")
            if column is not None and (found_dataset.ndim != 2 or not 0 <= column < found_dataset.shape[1]):
                raise SpecError(f"{path}{dataset} is {found_dataset.ndim}-D of shape {found_dataset.shape}, which "
                                f"has no column {column} (the status of {name!r})")
            if found_dataset.dtype.kind not in "iu":
                raise SpecError(f"{path}{dataset} holds {found_dataset.dtype} values; status codes are integers")
            status_found[name] = Hdf5(path, dataset, column=None if column is None else int(column))
    return _build(path, found, status_found, id=id, table=table, x=x, step=step, start=start, origin=origin,
                  time_zone=time_zone, columns=columns, codes=codes)


def from_npy(path: str | os.PathLike[str], *, table: str = "t", columns: Iterable[Column] | None = None,
             step: Any = None, start: Any = None, time_zone: str | None = None,
             id: str | None = None) -> RecordingSpec:
    """A spec of a 1-D .npy file: one column, named after the file, and
    with `step=` an x column of evenly spaced rows (as `from_hdf5`)."""
    path = os.path.abspath(os.fspath(path))
    try:
        loaded = np.load(path, mmap_mode="r")
        dtype = loaded.dtype
    except OSError as error:
        raise _os_error(path, error, "opened") from error
    except ValueError as error:
        raise SpecError(f"{path} is not a .npy file: {error}") from None
    if loaded.ndim != 1:
        raise SpecError(f"{path} holds a {loaded.ndim}-D array; from_npy makes a column of a 1-D one")
    name = os.path.splitext(os.path.basename(path))[0]
    return _build(path, [(name, Npy(path), _numpy_type(dtype, path))], {}, id=id, table=table, x=None, step=step,
                  start=start, origin=None, time_zone=time_zone, columns=columns, codes=None)


def from_raw(path: str | os.PathLike[str], dtype: str, *, offset: int | None = None, stride: int | None = None,
             table: str = "t", columns: Iterable[Column] | None = None, step: Any = None, start: Any = None,
             time_zone: str | None = None, id: str | None = None) -> RecordingSpec:
    """A spec of a raw binary file of `dtype` values: one column, named
    after the file, and with `step=` an x column (as `from_hdf5`)."""
    path = os.path.abspath(os.fspath(path))
    spec = Raw(path, dtype, offset=offset, stride=stride)
    name = os.path.splitext(os.path.basename(path))[0]
    return _build(path, [(name, spec, _numpy_type(np.dtype(dtype), path))], {}, id=id, table=table, x=None,
                  step=step, start=start, origin=None, time_zone=time_zone, columns=columns, codes=None)


def from_csv(path: str | os.PathLike[str], headers: Iterable[str] | Mapping[str, str] | None = None, *,
             table: str = "t", columns: Iterable[Column] | None = None, status: Mapping[str, str] | None = None,
             x: str | None = None, origin: Any = None, step: Any = None, start: Any = None,
             time_zone: str | None = None, codes: Iterable[StatusCode] | None = None,
             format: CsvFormat | None = None, id: str | None = None) -> RecordingSpec:
    """A spec of a CSV's columns: those `headers` names (default every
    column but status columns), each named by its header, or by the keys of
    a map {"force": "Force (N)"}. Columns are `double` unless `columns=`
    describes them (`ss.Column`s, as `from_hdf5`). `status` maps a column to
    the header of its status codes. x is a column (`x=`; numbers counted
    from `origin=` in its unit are datetimes), or evenly spaced rows
    (`step=`, `start=`), or none: rows only. Only the header is read: cells
    are parsed when read, and one that does not parse raises."""
    path = os.path.abspath(os.fspath(path))
    if format is not None and not isinstance(format, CsvFormat):
        raise SpecError(f"format is an ss.CsvFormat, not {type(format).__name__}")
    _, found_headers = read_header(path, format)
    if found_headers is None:
        raise SpecError(f"{path}: from_csv names columns by the header; for a file without one, build the spec "
                        "with ss.Csv(column_number=...)")
    status = dict(status or {})
    for column, header in status.items():
        if header not in found_headers:
            raise SpecError(f"status= names {header!r} for {column!r}, which is not a column of {path}")
    if headers is None:
        named = {h: h for h in found_headers if h not in status.values()}
    elif isinstance(headers, str):
        raise SpecError("headers is a list of a CSV's headers, or a map {column: header}, not one text")
    elif isinstance(headers, Mapping):
        named = dict(headers)
    else:
        named = {h: h for h in headers}
    for header in named.values():
        if header not in found_headers:
            raise SpecError(f"headers names {header!r}, which is not a column of {path}; its columns are "
                            f"{', '.join(map(repr, found_headers))}")
    if x is not None and x not in named and x in found_headers and step is None:
        named = {x: x, **named}  # the x column is a column of the table
    found = [(name, Csv(path, header, format=format), "double") for name, header in named.items()]
    status_found = {column: Csv(path, header, format=format) for column, header in status.items()}
    return _build(path, found, status_found, id=id, table=table, x=x, step=step, start=start, origin=origin,
                  time_zone=time_zone, columns=columns, codes=codes)


__all__ = ["from_csv", "from_hdf5", "from_npy", "from_raw", "x_range"]
