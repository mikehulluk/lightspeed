"""Making specs from files: one helper per kind (doc/seriessource.md, 7.7).

Each describes a file as it is and writes nothing: it reads only what names
and types the columns (an HDF5 file's datasets, a .npy header, a CSV's
header line), never values.
"""

from __future__ import annotations

import os
from typing import Any, Iterable, Mapping

import numpy as np

from .arrays import ArraySpec, Hdf5, Npy, Raw, _h5py, _os_error
from .csvarrays import DEFAULT_FORMAT, CsvColumn, CsvFormat, _CsvCore, _Parser
from .errors import SpecError
from .recordings import VALID_INVALID, Column, Part, RecordingSpec, StatusCode, Table
from .timeindex import (
    PERIODS,
    SECONDS,
    Index,
    IrregularCalendar,
    IrregularTime,
    NoIndex,
    RegularCalendar,
    RegularTime,
    parse_calendar_step,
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


def _index(*, step: str | None, start: Any, time: str | None, unit: str | None, time_zone: str | None,
           time_type: str | None) -> Index:
    if step is not None and time is not None:
        raise SpecError("give step= (evenly spaced rows) or time= (a column of times), not both")
    calendar = False
    if step is not None:
        try:
            parse_calendar_step(step, "step")
            calendar = True
        except SpecError:
            pass
    if time_zone is not None and not (calendar or time_type in ("date", "calendarPeriod")):
        raise SpecError("time_zone= says where a calendar day begins: give it with a calendar step (\"1 day\") or a "
                        "column of dates or periods")
    if step is not None:
        if unit is not None:
            raise SpecError("unit= is the unit of a time column's numbers; with step= the step carries its unit")
        if calendar:
            if start is None:
                raise SpecError("a calendar step needs start=, the first period (such as \"2024-03-30\")")
            return RegularCalendar(start=start, step=step, time_zone=time_zone)
        return RegularTime(start=start, step=step)
    if time is not None:
        if time_type == "datetime":
            if unit is not None or start is not None:
                raise SpecError(f"the time column {time!r} holds date-times, so it takes no unit= or start=")
            return IrregularTime(column=time)
        if time_type in ("double", "integer", "natural"):
            if unit not in SECONDS:
                raise SpecError(f"the time column {time!r} holds numbers: give unit=, one of {', '.join(SECONDS)}")
            return IrregularTime(column=time, unit=unit, start=start)
        if time_type in ("date", "calendarPeriod"):
            if start is not None:
                raise SpecError(f"the time column {time!r} holds calendar periods, so it takes no start=")
            if time_type == "date" and unit not in PERIODS:
                raise SpecError(f"the time column {time!r} holds dates: give unit=, the period each begins "
                                f"({', '.join(PERIODS)})")
            return IrregularCalendar(column=time, unit=unit if time_type == "date" else None, time_zone=time_zone)
        raise SpecError(f"the time column {time!r} is {time_type}, which holds no times")
    if start is not None or unit is not None:
        raise SpecError("start= and unit= go with step= or time=")
    return NoIndex()


def _build(source: str, found: list[tuple[str, ArraySpec, str]], status_found: Mapping[str, ArraySpec], *,
           id: str | None, step: str | None, start: Any, time: str | None, unit: str | None,
           time_zone: str | None, types: Mapping[str, str] | None, units: Mapping[str, str] | None,
           categories: Mapping[str, Mapping[int, str]] | None, codes: Iterable[StatusCode] | None) -> RecordingSpec:
    names = [name for name, _, _ in found]
    for what, mapping in (("types", types), ("units", units), ("categories", categories),
                          ("status", status_found)):
        unknown = [key for key in (mapping or {}) if key not in names]
        if unknown:
            raise SpecError(f"{what}= names {', '.join(map(repr, unknown))}, which is not a column of {source}; its "
                            f"columns are {', '.join(map(repr, names))}")
    if time is not None and time not in names:
        raise SpecError(f"time= names {time!r}, which is not a column of {source}; its columns are "
                        f"{', '.join(map(repr, names))}")
    dtypes = {name: (types or {}).get(name, inferred) for name, _, inferred in found}
    for name in categories or {}:
        dtypes[name] = "category"
    columns = [Column(name, dtypes[name], unit=(units or {}).get(name),
                      categories=(categories or {}).get(name)) for name in names]
    index = _index(step=step, start=start, time=time, unit=unit, time_zone=time_zone,
                   time_type=dtypes.get(time) if time is not None else None)
    part = Part(arrays={name: spec for name, spec, _ in found}, status=dict(status_found) or None)
    if codes is not None and not status_found:
        raise SpecError("codes= says what status codes mean: give it with status=")
    status_codes = (tuple(codes) if codes is not None else VALID_INVALID) if status_found else None
    stem = os.path.splitext(os.path.basename(source))[0]
    return RecordingSpec(id=stem if id is None else id, tables=[Table("t", index, columns, [part])],
                         status_codes=status_codes)


_COMMON = ("step", "start", "time", "unit", "time_zone", "types", "units", "categories", "codes", "id")


def from_hdf5(path: str | os.PathLike[str], datasets: str | Iterable[str] | Mapping[str, str], *,
              status: Mapping[str, str] | None = None, step: str | None = None, start: Any = None,
              time: str | None = None, unit: str | None = None, time_zone: str | None = None,
              types: Mapping[str, str] | None = None, units: Mapping[str, str] | None = None,
              categories: Mapping[str, Mapping[int, str]] | None = None, codes: Iterable[StatusCode] | None = None,
              id: str | None = None) -> RecordingSpec:
    """A spec of HDF5 datasets, one column each, named by their last name
    (`/force` is `force`), or by the keys of a map {"x": "/a/x"}. `status`
    maps a column to the dataset of its status codes."""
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
            if handle[dataset].dtype.kind not in "iu":
                raise SpecError(f"{path}{dataset} holds {handle[dataset].dtype} values; status codes are integers")
    status_found = {column: Hdf5(path, dataset) for column, dataset in (status or {}).items()}
    return _build(path, found, status_found, id=id, step=step, start=start, time=time, unit=unit,
                  time_zone=time_zone, types=types, units=units, categories=categories, codes=codes)


def from_npy(path: str | os.PathLike[str], *, step: str | None = None, start: Any = None, time_zone: str | None = None,
             types: Mapping[str, str] | None = None, units: Mapping[str, str] | None = None,
             categories: Mapping[str, Mapping[int, str]] | None = None, id: str | None = None) -> RecordingSpec:
    """A spec of a 1-D .npy file: one column, named after the file."""
    path = os.path.abspath(os.fspath(path))
    try:
        dtype = np.load(path, mmap_mode="r").dtype
    except OSError as error:
        raise _os_error(path, error, "opened") from error
    except ValueError as error:
        raise SpecError(f"{path} is not a .npy file: {error}") from None
    name = os.path.splitext(os.path.basename(path))[0]
    return _build(path, [(name, Npy(path), _numpy_type(dtype, path))], {}, id=id, step=step, start=start, time=None,
                  unit=None, time_zone=time_zone, types=types, units=units, categories=categories, codes=None)


def from_raw(path: str | os.PathLike[str], dtype: str, *, offset: int | None = None, stride: int | None = None,
             step: str | None = None, start: Any = None, time_zone: str | None = None,
             types: Mapping[str, str] | None = None, units: Mapping[str, str] | None = None,
             categories: Mapping[str, Mapping[int, str]] | None = None, id: str | None = None) -> RecordingSpec:
    """A spec of a raw binary file of `dtype` values: one column, named
    after the file."""
    path = os.path.abspath(os.fspath(path))
    spec = Raw(path, dtype, offset=offset, stride=stride)
    name = os.path.splitext(os.path.basename(path))[0]
    return _build(path, [(name, spec, _numpy_type(np.dtype(dtype), path))], {}, id=id, step=step, start=start,
                  time=None, unit=None, time_zone=time_zone, types=types, units=units, categories=categories,
                  codes=None)


def _header_names(path: str, format: CsvFormat | None) -> list[str] | None:
    core = object.__new__(_CsvCore)
    core.path = path
    core._format = (format or DEFAULT_FORMAT).resolved()
    core._parser = _Parser(core._format)
    try:
        with open(path, "rb") as handle:
            core._handle = handle
            core._size = os.fstat(handle.fileno()).st_size
            _, names = core._read_header()
    except OSError as error:
        raise _os_error(path, error, "opened") from error
    return names


def from_csv(path: str | os.PathLike[str], *, time: str | None = None, unit: str | None = None,
             start: Any = None, step: str | None = None, time_zone: str | None = None,
             columns: Iterable[str] | None = None, types: Mapping[str, str] | None = None,
             units: Mapping[str, str] | None = None, categories: Mapping[str, Mapping[int, str]] | None = None,
             status: Mapping[str, str] | None = None, codes: Iterable[StatusCode] | None = None,
             format: CsvFormat | None = None, id: str | None = None) -> RecordingSpec:
    """A spec of a CSV's columns, named by its header. Columns are `double`
    unless `types=` says otherwise; a `time=` column holds date-times, or
    numbers in `unit=` (s, ms…), or dates beginning a period (`unit=` a
    period), or periods (`types={col: "calendarPeriod"}`). Only the header
    is read: cells are parsed when read, and one that does not parse
    raises."""
    path = os.path.abspath(os.fspath(path))
    if format is not None and not isinstance(format, CsvFormat):
        raise SpecError("format is a CsvFormat")
    names = _header_names(path, format)
    if names is None:
        raise SpecError(f"{path}: from_csv names columns by the header; for a file without one, build the spec "
                        "with ss.CsvColumn(column_number=...)")
    status = dict(status or {})
    for column, source in status.items():
        if source not in names:
            raise SpecError(f"status= names {source!r} for {column!r}, which is not a column of {path}")
    data = list(columns) if columns is not None else [n for n in names if n not in status.values()]
    for name in data:
        if name not in names:
            raise SpecError(f"columns= names {name!r}, which is not a column of {path}; its columns are "
                            f"{', '.join(map(repr, names))}")
    if time is not None and time not in data and time in names:
        data.insert(0, time)  # the time column is a column of the table

    def inferred(name: str) -> str:
        if name != time:
            return "double"
        if unit in SECONDS:
            return "double"
        if unit in PERIODS:
            return "date"
        return "datetime"

    found = [(name, CsvColumn(path, name, format=format), inferred(name)) for name in data]
    status_found = {column: CsvColumn(path, source, format=format) for column, source in status.items()}
    return _build(path, found, status_found, id=id, step=step, start=start, time=time,
                  unit=unit, time_zone=time_zone, types=types,
                  units=units, categories=categories, codes=codes)


__all__ = ["from_csv", "from_hdf5", "from_npy", "from_raw"]
