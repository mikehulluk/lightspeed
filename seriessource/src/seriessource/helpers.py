"""Making specs from files: one helper per kind (doc/seriessource.md, 7.7).

Each describes a file as it is and writes nothing: it reads only what names
and types the columns (an HDF5 file's datasets, a .npy header, a CSV's
header line), never values.
"""

from __future__ import annotations

import os
import re
from dataclasses import replace
from typing import Any, Iterable, Mapping

import numpy as np

from .arrays import ArraySpec, Hdf5, Npy, Raw, _h5py, _os_error
from .csvarrays import Csv, CsvFormat, read_header
from .errors import SpecError
from .recordings import VALID_INVALID, Column, Part, RecordingSpec, StatusCode, Table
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
    column reads it: the one rule of the helpers' `step=` and the writer's
    `x=ss.Range(...)`. A calendar step ("1 day", "1 month") makes a column
    of dates (days) or calendar periods, named by the period; a moment
    start a `datetime` column; a duration step from an elapsed start ("0 s",
    "5 ms") a `double` column in the start's unit; any other range a
    `double` column of its numbers. `name` names it instead (default the
    period, else "time")."""
    kind = _calendar_kind(x.step)
    if kind is not None:
        return Column(name or kind, "date" if kind == "day" else "calendarPeriod", time_zone=time_zone), x
    if time_zone is not None:
        raise SpecError(_ZONE_WITHOUT_CALENDAR)
    name = name or "time"
    if _MOMENT.match(x.start):
        return Column(name, "datetime"), x
    try:
        seconds = parse_duration(x.step, "step")
    except SpecError:
        return Column(name, "double"), x
    try:
        elapsed = parse_duration(x.start, "start")
    except SpecError:
        raise SpecError(f"a range whose step is a duration ({x.step!r}) starts at a moment "
                        f"(\"2026-12-18T09:00:00Z\") or an elapsed time (\"0 s\"), not {x.start!r}") from None
    unit = x.start.split(" ")[1]
    return (Column(name, "double", unit=unit),
            Range(elapsed / SECONDS[unit], seconds / SECONDS[unit], start_row=x.start_row))


def _range_x(step: Any, start: Any, time_zone: str | None, names: list[str]) -> tuple[Column, Range]:
    """The x column a helper adds for evenly spaced rows, and its range
    (`_range_column`): `step` is a calendar step, whose `start` is the first
    period, or a duration, whose `start` is a moment or an elapsed time
    (default "0 s")."""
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
                                f"{step!r}; for a range of other numbers, build the table with ss.Range") from None
        elapsed = _duration_seconds(start, "start")
        if start is None:
            start = "0 s"
        elif elapsed is not None:
            start = f"{exact(elapsed)} s"
    column, made = _range_column(Range(start, step), time_zone=time_zone)
    return _named(column, names), made


def _named(column: Column, names: list[str]) -> Column:
    if column.name in names:
        raise SpecError(f"the x column a step adds is called {column.name!r}, and the file already has a column "
                        f"called {column.name!r}: leave it out, or rename it (a map of names, or columns=)")
    return column


def _build(source: str, found: list[tuple[str, ArraySpec, str]], status_found: Mapping[str, ArraySpec], *,
           id: str | None, x: str | None, step: Any, start: Any, origin: Any, time_zone: str | None,
           types: Mapping[str, str] | None, units: Mapping[str, str] | None,
           categories: Mapping[str, Mapping[int, str]] | None, codes: Iterable[StatusCode] | None,
           step_names: tuple[str, str] = ("step", "start")) -> RecordingSpec:
    names = [name for name, _, _ in found]
    for what, mapping in (("types", types), ("units", units), ("categories", categories),
                          ("status", status_found)):
        unknown = [key for key in (mapping or {}) if key not in names]
        if unknown:
            raise SpecError(f"{what}= names {', '.join(map(repr, unknown))}, which is not a column of {source}; its "
                            f"columns are {', '.join(map(repr, names))}")
    if x is not None and step is not None:
        raise SpecError(f"give x= (a column of x values) or {step_names[0]}= (evenly spaced rows), not both")
    if x is not None and x not in names:
        raise SpecError(f"x= names {x!r}, which is not a column of {source}; its columns are "
                        f"{', '.join(map(repr, names))}")
    if step is None and start is not None:
        raise SpecError(f"{step_names[1]}= is the first x of evenly spaced rows: give it with {step_names[0]}=")
    if origin is not None and x is None:
        raise SpecError("origin= is the moment an x column of numbers counts from: give it with x=")
    dtypes = {name: (types or {}).get(name, inferred) for name, _, inferred in found}
    for name in categories or {}:
        dtypes[name] = "category"
    arrays = {name: spec for name, spec, _ in found}
    if origin is not None:
        unit = (units or {}).get(x)
        if unit not in SECONDS:
            raise SpecError(f"origin= makes the x column {x!r} datetimes counted in its unit from a moment: give its "
                            f"unit in units= ({', '.join(SECONDS)}), not {unit!r}")
        arrays[x] = replace(arrays[x], unit=unit, origin=origin)
        dtypes[x] = "datetime"
    if x is not None and time_zone is not None and dtypes[x] not in CALENDAR_TYPES:
        raise SpecError(f"time_zone says where a calendar day begins: the x column {x!r} is {dtypes[x]}; give it "
                        "types={...: \"date\"} or \"calendarPeriod\"")
    columns = [Column(name, dtypes[name], unit=None if name == x and origin is not None else (units or {}).get(name),
                      categories=(categories or {}).get(name),
                      time_zone=time_zone if name == x else None) for name in names]
    if step is not None:
        column, made = _range_x(step, start, time_zone, names)
        columns.insert(0, column)
        arrays = {column.name: made, **arrays}
        x = column.name
    elif time_zone is not None and x is None:
        raise SpecError("time_zone says where a calendar day begins: give it with a calendar x")
    part = Part(arrays=arrays, status=dict(status_found) or None)
    if codes is not None and not status_found:
        raise SpecError("codes= says what status codes mean: give it with status=")
    status_codes = (tuple(codes) if codes is not None else VALID_INVALID) if status_found else None
    return RecordingSpec(id=_default_id(source) if id is None else id,
                         tables=[Table("t", columns=columns, parts=[part], x=x)], status_codes=status_codes)


def _default_id(source: str) -> str:
    """The file's name without its extension, made a valid id: characters
    an id may not hold become "_", and it begins with a letter or digit."""
    stem = os.path.splitext(os.path.basename(source))[0]
    made = re.sub(r"^[^A-Za-z0-9]+", "", re.sub(r"[^A-Za-z0-9._-]+", "_", stem))
    return made or "recording"


def from_hdf5(path: str | os.PathLike[str], datasets: str | Iterable[str] | Mapping[str, str], *,
              status: Mapping[str, str] | None = None, step: Any = None, start: Any = None,
              x: str | None = None, origin: Any = None, time_zone: str | None = None,
              types: Mapping[str, str] | None = None, units: Mapping[str, str] | None = None,
              categories: Mapping[str, Mapping[int, str]] | None = None, codes: Iterable[StatusCode] | None = None,
              id: str | None = None) -> RecordingSpec:
    """A spec of HDF5 datasets, one column each, named by their last name
    (`/force` is `force`), or by the keys of a map {"x": "/a/x"}. `status`
    maps a column to the dataset of its status codes. x is a column (`x=`,
    numbers counted from `origin=` in its unit are datetimes), or evenly
    spaced rows (`step=`, `start=`: an x column `time`, or a calendar's
    `day`, `month`...), or none."""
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
        for name, dataset in named.items():
            if dataset not in handle or not isinstance(handle[dataset], h5py.Dataset):
                raise SpecError(f"{path} has no dataset {dataset}")
            dtype = handle[dataset].dtype
            where = f"{path}{dataset if dataset.startswith('/') else '/' + dataset}"
            if handle[dataset].ndim != 1:
                raise SpecError(f"{where} is {handle[dataset].ndim}-D, and from_hdf5 makes a column of a 1-D "
                                "dataset: for a column of a 2-D one, build the table with "
                                f"ss.Hdf5({path!r}, {dataset!r}, column=...)")
            if h5py.check_enum_dtype(dtype) is not None:
                raise SpecError(f"{where} is an enum, which is not read yet: store it as integers and give "
                                "categories={...} (section 7.1)")
            if h5py.check_string_dtype(dtype) is not None:
                inferred = "text"
            else:
                inferred = _numpy_type(dtype, where)
            found.append((name, Hdf5(path, dataset), inferred))
        for column, dataset in (status or {}).items():
            if dataset not in handle or not isinstance(handle[dataset], h5py.Dataset):
                raise SpecError(f"{path} has no dataset {dataset} (the status of {column!r})")
            if handle[dataset].ndim != 1:
                raise SpecError(f"{path}{dataset} is {handle[dataset].ndim}-D (the status of {column!r}); status "
                                "codes are a 1-D dataset")
            if handle[dataset].dtype.kind not in "iu":
                raise SpecError(f"{path}{dataset} holds {handle[dataset].dtype} values; status codes are integers")
    status_found = {column: Hdf5(path, dataset) for column, dataset in (status or {}).items()}
    return _build(path, found, status_found, id=id, x=x, step=step, start=start, origin=origin,
                  time_zone=time_zone, types=types, units=units, categories=categories, codes=codes)


def from_npy(path: str | os.PathLike[str], *, step: Any = None, start: Any = None, time_zone: str | None = None,
             types: Mapping[str, str] | None = None, units: Mapping[str, str] | None = None,
             categories: Mapping[str, Mapping[int, str]] | None = None, id: str | None = None) -> RecordingSpec:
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
    return _build(path, [(name, Npy(path), _numpy_type(dtype, path))], {}, id=id, x=None, step=step, start=start,
                  origin=None, time_zone=time_zone, types=types, units=units, categories=categories, codes=None)


def from_raw(path: str | os.PathLike[str], dtype: str, *, offset: int | None = None, stride: int | None = None,
             step: Any = None, start: Any = None, time_zone: str | None = None,
             types: Mapping[str, str] | None = None, units: Mapping[str, str] | None = None,
             categories: Mapping[str, Mapping[int, str]] | None = None, id: str | None = None) -> RecordingSpec:
    """A spec of a raw binary file of `dtype` values: one column, named
    after the file, and with `step=` an x column (as `from_hdf5`)."""
    path = os.path.abspath(os.fspath(path))
    spec = Raw(path, dtype, offset=offset, stride=stride)
    name = os.path.splitext(os.path.basename(path))[0]
    return _build(path, [(name, spec, _numpy_type(np.dtype(dtype), path))], {}, id=id, x=None, step=step,
                  start=start, origin=None, time_zone=time_zone, types=types, units=units, categories=categories,
                  codes=None)


def from_csv(path: str | os.PathLike[str], *, x: str | None = None, origin: Any = None,
             x_start: Any = None, x_step: Any = None, time_zone: str | None = None,
             columns: Iterable[str] | None = None, types: Mapping[str, str] | None = None,
             units: Mapping[str, str] | None = None, categories: Mapping[str, Mapping[int, str]] | None = None,
             status: Mapping[str, str] | None = None, codes: Iterable[StatusCode] | None = None,
             format: CsvFormat | None = None, id: str | None = None) -> RecordingSpec:
    """A spec of a CSV's columns, named by its header. Columns are `double`
    unless `types=` says otherwise. x is a column (`x=`: its type and unit
    as any column's; numbers counted from `origin=` in its unit are
    datetimes), or evenly spaced rows (`x_step=`, `x_start=`: an added x
    column, `time` or a calendar's `day`, `month`...), or none: rows only.
    Only the header is read: cells are parsed when read, and one that does
    not parse raises."""
    path = os.path.abspath(os.fspath(path))
    if format is not None and not isinstance(format, CsvFormat):
        raise SpecError("format is a CsvFormat")
    _, names = read_header(path, format)
    if names is None:
        raise SpecError(f"{path}: from_csv names columns by the header; for a file without one, build the spec "
                        "with ss.Csv(column_number=...)")
    status = dict(status or {})
    for column, source in status.items():
        if source not in names:
            raise SpecError(f"status= names {source!r} for {column!r}, which is not a column of {path}")
    data = list(columns) if columns is not None else [n for n in names if n not in status.values()]
    for name in data:
        if name not in names:
            raise SpecError(f"columns= names {name!r}, which is not a column of {path}; its columns are "
                            f"{', '.join(map(repr, names))}")
    if x is not None and x not in data and x in names:
        data.insert(0, x)  # the x column is a column of the table
    found = [(name, Csv(path, name, format=format), "double") for name in data]
    status_found = {column: Csv(path, source, format=format) for column, source in status.items()}
    return _build(path, found, status_found, id=id, x=x, step=x_step, start=x_start, origin=origin,
                  time_zone=time_zone, types=types, units=units, categories=categories, codes=codes,
                  step_names=("x_step", "x_start"))


__all__ = ["from_csv", "from_hdf5", "from_npy", "from_raw"]
