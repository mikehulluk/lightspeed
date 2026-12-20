"""Datasets, as capture and drawing hold them: each a seriessource
`RecordingSpec`, an `.ssrec` beside its files.

- **Making one**: `csv_dataset` writes columns held in memory as a CSV,
  with `ss.RecordingWriter`, into a scratch folder for this process, and
  wraps the checked spec in a `Dataset`; `as_dataset` takes a spec or an
  `.ssrec` path. A table's `x` is one of its columns, or an `ss.Range`, or
  none.
- **Sharing one** between build steps: `write_dataset(dataset, path)` saves
  `path` (an `.ssrec`) with the dataset's scratch files beside it, and
  `read_dataset(path)` loads it. A figure that plots a column of a dataset
  read this way (`dataset["column"]`, a `ColumnValues`) refers to it, by id
  and `dataSha256`, rather than holding a copy.
- **Reading one**: `read_table` gives columns as seriessource's types, the
  table's x in lightspeed's axis coordinates (`lightspeed.axis_x`), and
  where a line breaks (`joins_previous`).
- **Saving one** beside a package: `save_dataset`, its files copied in by
  `ss.bundle`, which verifies every copy.

What the data does not allow is a ValueError.
"""

from __future__ import annotations

import atexit
import datetime as _datetime
import itertools
import math
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import figo
import numpy as np
import seriessource as ss


# line, scatter and stem artists read their columns whole: above this many
# rows a column is drawn as a timeSeries artist (lightspeed), or refused. The
# format's rule (figo).
MAX_ARTIST_ROWS = figo.MAX_ARTIST_ROWS

DATA_TYPES = tuple(ss.DATA_TYPES)

# Where the writer API's files are written before a package holds them.
_scratch_folder: Path | None = None
_scratch_counter = itertools.count()


def scratch_folder() -> Path:
    """This process's folder for the files the writer API writes: made when
    first needed, removed when the process ends."""
    global _scratch_folder
    if _scratch_folder is None:
        _scratch_folder = Path(tempfile.mkdtemp(prefix="figo-data-"))
        atexit.register(shutil.rmtree, _scratch_folder, True)
    return _scratch_folder


def scratch_path(stem: str, suffix: str) -> Path:
    """A new file name in its own folder of the scratch folder, `<stem><suffix>`."""
    folder = scratch_folder() / f"{next(_scratch_counter):06d}"
    folder.mkdir()
    return folder / f"{stem}{suffix}"


def _in_scratch(path: str | os.PathLike[str]) -> bool:
    return _scratch_folder is not None and Path(path).is_relative_to(_scratch_folder)


# --- making one ---------------------------------------------------------------


@dataclass
class CsvColumn:
    """A column's values and what describes it, for `csv_dataset`."""

    values: list[Any]
    dtype: str | None = None
    label: str | None = None
    unit: str | None = None
    description: str | None = None
    nullable: bool | None = None
    categories: Mapping[int, str] | None = None

    def described(self, name: str) -> ss.Column:
        """The column, named `name`, as seriessource describes it."""
        dtype = self.dtype or _infer_kind(self.values)
        nullable = any(_is_missing(value) for value in self.values) if self.nullable is None else self.nullable
        return ss.Column(name, dtype, label=self.label, unit=self.unit, description=self.description,
                         nullable=nullable or None, categories=self.categories)


def column(
    values: Sequence[Any],
    *,
    dtype: str | None = None,
    label: str | None = None,
    unit: str | None = None,
    description: str | None = None,
    nullable: bool | None = None,
    categories: Mapping[int, str] | None = None,
) -> CsvColumn:
    """A column for `csv_dataset`. `dtype` is one of seriessource's column
    types (`double`, `integer`, `natural`, `boolean`, `text`, `category`,
    `date`, `datetime`, `calendarPeriod`); left out, it is taken from the
    values (booleans, whole numbers, numbers, else text)."""
    return CsvColumn(values=list(values), dtype=dtype, label=label, unit=unit, description=description,
                     nullable=nullable, categories=categories)


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or (
        isinstance(value, np.datetime64) and np.isnat(value))


def _infer_kind(values: Sequence[Any]) -> str:
    present = [value for value in values if not _is_missing(value)]
    if not present:
        return "text"
    if all(isinstance(value, (bool, np.bool_)) for value in present):
        return "boolean"
    if all(isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)) for value in present):
        return "natural" if all(value >= 0 for value in present) else "integer"
    if all(isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))
           for value in present):
        return "double"
    if all(isinstance(value, _datetime.date) and not isinstance(value, _datetime.datetime) for value in present):
        return "date"
    if all(isinstance(value, _datetime.datetime) for value in present):
        return "datetime"
    if all(isinstance(value, np.datetime64) for value in present):
        units = {np.datetime_data(value.dtype)[0] for value in present}
        # Whole months (datetime64[M]) are calendar periods, "2024-01".
        return "date" if units == {"D"} else "calendarPeriod" if units == {"M"} else "datetime"
    return "text"


def _write_values(column: ss.Column, values: Sequence[Any]) -> Any:
    """`values` as the writer takes them for `column`: no value is None, or NaN."""
    if column.dtype == "double":
        return np.array([math.nan if value is None else value for value in values], dtype=np.float64)
    if column.dtype == "boolean" and not column.is_nullable:
        return np.array(values, dtype=bool)
    if column.dtype == "calendarPeriod" and any(isinstance(value, np.datetime64) for value in values):
        return [None if _is_missing(value) else str(value.astype("datetime64[M]")) for value in values]
    if column.dtype in ("date", "datetime") and any(isinstance(value, np.datetime64) for value in values):
        return np.array(values, dtype="datetime64[D]" if column.dtype == "date" else "datetime64[ns]")
    return list(values)


def provenance_of(provenance: Any) -> dict[str, Any] | None:
    """`provenance` as a spec's `provenance` object: a mapping as it is, or
    an object with `origin`, `release_date` and `url` (limelight's
    `SourceProvenance`)."""
    if provenance is None or isinstance(provenance, Mapping):
        return None if provenance is None else dict(provenance)
    found = {"origin": provenance.origin, "releaseDate": provenance.release_date, "url": provenance.url}
    return {key: value for key, value in found.items() if value is not None}


def csv_dataset(
    *,
    id: str,
    columns: Mapping[str, CsvColumn | Sequence[Any]],
    title: str | None = None,
    x: str | ss.Column | None = None,
    step: Any = None,
    start: Any = None,
    provenance: Any = None,
    sign: Sequence[Any] = (),
) -> "Dataset":
    """A dataset of columns held in memory, written now as a CSV (with
    `ss.RecordingWriter`, into this process's scratch folder) and checked;
    `write_dataset(...)` saves it for other build steps. Every column has
    one length. `sign` are `ss.RecordingWriter`'s `sign=` callables.

    `x` is what the rows are ordered along (doc/seriessource.md, 7.2): the
    name of one of `columns`, whose values never decrease; or, with `step=`
    (and `start=`), evenly spaced rows with nothing written, in a column
    `x` names (default `time`, or the period of a calendar step), or that
    `x` is (an `ss.Column`, for a unit: `ss.Column("time", "double",
    unit="us")`), as `ss.RecordingWriter.table` reads them; or None, rows
    only."""
    specs = {name: spec if isinstance(spec, CsvColumn) else column(spec) for name, spec in columns.items()}
    if not specs:
        raise ValueError(f"dataset {id!r} has no columns")
    lengths = {len(spec.values) for spec in specs.values()}
    if len(lengths) != 1:
        raise ValueError(f"dataset {id!r}: its columns have different lengths: {sorted(lengths)}")
    described = [spec.described(name) for name, spec in specs.items()]
    x_name = x
    if isinstance(x, ss.Column):
        if step is None:
            raise ValueError(f"dataset {id!r}: x is an ss.Column for evenly spaced rows: give step= with it")
        x_name = x.name
    path = scratch_path(id, ".csv")
    try:
        with ss.RecordingWriter(path, id=id, title=title, provenance=provenance_of(provenance),
                                sign=list(sign) or None) as out:
            out.table(id, columns=[x, *described] if isinstance(x, ss.Column) else described, x=x_name, step=step,
                      start=start)
            out.write(id, {column.name: _write_values(column, spec.values)
                           for column, spec in zip(described, specs.values())})
    except ss.Error as error:
        raise ValueError(f"dataset {id!r}: {error}") from error
    return Dataset(out.spec, csv_columns=specs)


# --- a dataset ----------------------------------------------------------------

class ColumnValues(np.ndarray):
    """A column's values as a `Dataset` hands them out (`dataset[column]`):
    an ndarray that knows the dataset and column it is, so a figure plotting
    it refers to that dataset's column rather than copying it (`column_of`).
    It keeps its dataset alive, and nothing else keeps it: a slice or a
    result computed from it is a plain array of values."""

    dataset: "Dataset"
    column: str


class Dataset:
    """A dataset: a seriessource `RecordingSpec` (`spec`), with its values
    to hand.

    `path` is the `.ssrec` it was read from (`read_dataset`), for a dataset
    shared between build steps, which a figure refers to rather than holds;
    None for one this script made. `dataset[column]` is a column's values,
    read once, as seriessource's types (float64, int64, datetime64, ...).
    """

    def __init__(self, spec: ss.RecordingSpec, *, path: Path | None = None,
                 csv_columns: Mapping[str, CsvColumn] | None = None, keep_alive: Any = None) -> None:
        if not isinstance(spec, ss.RecordingSpec):
            raise TypeError(f"a dataset is a seriessource RecordingSpec, not {type(spec).__name__}")
        self.spec = spec
        self.path = path
        # The values a csv_dataset was made from, so a captured figure can add columns to it.
        self.csv_columns = dict(csv_columns) if csv_columns is not None else None
        # What made it, when a captured figure did (its CapturingDataset): a
        # later copy, with more columns, replaces it in a report.
        self.origin: Any = None
        # What must live as long as it: the figure package whose scratch
        # folder holds its files, for one a package held.
        self.keep_alive = keep_alive
        self._values: dict[str, np.ndarray] = {}
        self._data_sha256: str | None = None

    @property
    def id(self) -> str:
        return self.spec.id

    @property
    def title(self) -> str | None:
        return self.spec.title

    @property
    def columns(self) -> list[str]:
        return [column.name for table in self.spec.tables for column in table.columns]

    def column(self, name: str) -> ss.Column:
        return self.spec.column(name)

    def dtype(self, name: str) -> str:
        return self.spec.column(name).dtype

    @property
    def data_sha256(self) -> str:
        """The recording's `dataSha256`: what its values are, never where."""
        if self._data_sha256 is None:
            self._data_sha256 = self.spec.data_sha256()
        return self._data_sha256

    def __contains__(self, column: object) -> bool:
        return column in self.columns

    def __getitem__(self, column: str) -> np.ndarray:
        values = self._values.get(column)
        if values is None:
            if column not in self.columns:
                raise KeyError(f"dataset {self.id!r} has no column {column!r}; it has {', '.join(self.columns)}")
            values = read_table(self.spec, [column]).values[column].view(ColumnValues)
            values.setflags(write=False)
            values.dataset, values.column = self, column
            self._values[column] = values
        return values

    def __repr__(self) -> str:
        where = f" from {self.path}" if self.path is not None else ""
        return f"<Dataset {self.id!r}{where}: {', '.join(self.columns)}>"


def column_of(values: Any) -> tuple[Dataset, str] | None:
    """The dataset and column `values` is, if a `Dataset` handed it out."""
    if type(values) is not ColumnValues or not hasattr(values, "dataset"):
        return None
    return values.dataset, values.column


def as_dataset(value: Any) -> Dataset:
    """A `Dataset`, a `RecordingSpec` (checked, if it is not), or the path of an `.ssrec`, as a Dataset."""
    if isinstance(value, Dataset):
        return value
    if isinstance(value, ss.RecordingSpec):
        # A package's arrays are all checked: one that is not yet is checked
        # against its files as they are now (what the script drew).
        if not value.is_checked:
            value = value.checked()
        return Dataset(value)
    if isinstance(value, (str, os.PathLike)):
        return read_dataset(value)
    raise TypeError(f"a dataset is a Dataset, a seriessource RecordingSpec or an .ssrec path, not "
                    f"{type(value).__name__}")


def read_dataset(path: str | os.PathLike[str]) -> Dataset:
    """The dataset saved at `path` (an `.ssrec`, or an HDF5 file holding its
    own spec), for a build step to plot: every array must have block checks,
    which may name files anywhere (`confine="checked"`)."""
    path = Path(os.path.abspath(path))
    return Dataset(load_spec(path, confine="checked", what=str(path)), path=path)


def write_dataset(dataset: Dataset | ss.RecordingSpec, path: str | os.PathLike[str]) -> Path:
    """Saves `dataset` as the `.ssrec` `path`, for other build steps to read
    (`read_dataset`) and a report to add: the files the writer API wrote are
    copied beside it (`<stem>.csv`); a file the script named stays where it
    is, named relative to `path`. What is at `path` is replaced. Returns
    `path`."""
    dataset = as_dataset(dataset)
    target = Path(path)
    if target.suffix != ".ssrec":
        raise ValueError(f"{target}: a dataset is saved as an .ssrec")
    save_dataset(dataset.spec, target.parent, target.stem, bundle=False)
    return target


# --- files --------------------------------------------------------------------


def save_dataset(spec: ss.RecordingSpec, folder: str | os.PathLike[str], stem: str, *,
                 bundle: bool) -> ss.RecordingSpec:
    """Saves `spec` as `<folder>/<stem>.ssrec` and returns the spec saved.
    With `bundle`, or when it reads a file the writer API wrote to the
    scratch folder, its files are copied beside it by `ss.bundle`, which
    verifies every copy against the spec's checks before naming it: each
    `<stem><suffix>`, then `<stem>-2<suffix>` for another of one suffix.
    Otherwise it names its files where they are. A `url` stays a url: a
    spec reading urls and files that must be copied raises."""
    folder = Path(os.path.abspath(folder))
    target = folder / f"{stem}.ssrec"
    files = spec.files()
    if not files or not (bundle or any(_in_scratch(path) for path in files)):
        folder.mkdir(parents=True, exist_ok=True)
        spec.save(target, overwrite=True)
        return spec
    try:
        return ss.bundle(spec, folder, target, overwrite=True)
    except ss.Error as error:
        raise ValueError(f"dataset {spec.id!r}: {error}") from error


def load_spec(path: Path, *, confine: bool | str, what: str) -> ss.RecordingSpec:
    """A package's `.ssrec`, loaded confined and required to be checked."""
    try:
        spec = ss.load(path, confine=confine)
    except ss.Error as error:
        raise ValueError(f"{what}: {error}") from error
    try:
        spec.require_checked(f"{what}: a package's arrays are all checked")
    except ss.SpecError as error:
        raise ValueError(str(error)) from error
    return spec


# --- reading ------------------------------------------------------------------


@dataclass
class TableData:
    """Columns of one table, read whole: `values` and `status` by column (as
    seriessource's types; status None for a column without), `x` each row's
    place on the table's axis (`lightspeed.axis_x`: days since 1970 for `utc`
    and `dates`, the numbers for `elapsed <unit>` and `number`, positions for
    a table without x), and `breaks` the rows a line does not join to the
    row before (where a part does not join the part before, 7.3)."""

    table: ss.Table
    rows: int
    values: dict[str, np.ndarray]
    status: dict[str, np.ndarray | None]
    x: np.ndarray | None
    breaks: list[int] = field(default_factory=list)

    @property
    def kind(self) -> str:
        return ss.axis_kind(self.table)

    def coordinates(self, name: str) -> list[float | None]:
        """Column `name` placed on an axis: the table's x column as lightspeed
        places it (`x`, so read with `x=True`), any other as `column_coordinates`."""
        if name == self.table.x:
            assert self.x is not None, "read the table with x=True"
            return [value if math.isfinite(value) else None for value in self.x.tolist()]
        column = self.table.columns[name]
        if column.time_zone is not None or column.render_anchor not in (None, "periodStart"):
            raise ValueError(f"column {name!r} places its periods by its time zone or render anchor, which only "
                                 "the table's x column does: make it the table's x")
        if column.dtype == "calendarPeriod":
            return month_ordinals(self.values[name], name)
        return column_coordinates(self.values[name])


def read_table(spec: ss.RecordingSpec, columns: Sequence[str], *, x: bool = False, limit: int | None = None,
               max_rows: int | None = None, what: str = "") -> TableData:
    """Reads `columns` of one table of `spec` (and with `x`, each row's place
    on its axis), the first `limit` rows or all; more than `max_rows` rows
    raises."""
    import lightspeed

    want = list(dict.fromkeys(columns))
    try:
        table = spec.table_of(*want) if want else spec.tables[0]
    except KeyError as error:
        raise ValueError(f"{what}dataset {spec.id!r} has no column {error}") from None
    except ss.SpecError as error:
        raise ValueError(f"{what}dataset {spec.id!r}: {error}; columns drawn together are in one table") from None
    with spec.open() as recording:
        reader = recording.tables[table.name]
        parts = list(reader.parts())
        total = sum(part.row_count for part in parts)
        if max_rows is not None and total > max_rows:
            raise ValueError(
                f"{what}dataset {spec.id!r} has {total:,} rows in table {table.name!r}, more than the "
                f"{max_rows:,} a line, scatter or stem artist reads whole: draw it as a timeSeries artist")
        rows = total if limit is None else min(total, limit)
        values: dict[str, np.ndarray] = {}
        status: dict[str, np.ndarray | None] = {}
        for name in want:
            column = recording.column(name)
            low = column.positions[0]
            status[name] = None if column.status is None else column.status.read(low, low + rows)
            values[name] = blank_invalid(spec, column.read(low, low + rows), status[name])
        breaks: list[int] = []
        x_pieces: list[np.ndarray] = []
        done = 0
        for part in parts:
            count = min(part.row_count, rows - done)
            if count <= 0:
                break
            if done and not part.joins_previous:
                breaks.append(done)
            if x:
                x_pieces.append(lightspeed.axis_x(part, 0, count))
            done += count
    x_values = (np.concatenate(x_pieces) if x_pieces else np.array([], dtype=float)) if x else None
    return TableData(table=table, rows=rows, values=values, status=status, x=x_values, breaks=breaks)


def blank_invalid(spec: ss.RecordingSpec, values: np.ndarray, codes: np.ndarray | None) -> np.ndarray:
    """The values with each row whose status code (`codes`, None for a
    column without) is not a valid one made no value."""
    if codes is None or not spec.status_codes:
        return values
    valid = [code.code for code in spec.status_codes if code.meaning == "valid"]
    missing = ~np.isin(codes, valid)
    if not missing.any():
        return values
    if values.dtype.kind == "M":
        out = values.copy()
        out[missing] = np.datetime64("NaT")
        return out
    if values.dtype.kind in "iub":
        out = values.astype(np.float64)
    elif values.dtype.kind == "O":
        out = values.copy()
        out[missing] = None
        return out
    else:
        out = values.copy()
    out[missing] = np.nan
    return out


def column_coordinates(values: np.ndarray) -> list[float | None]:
    """A column's values as x or y coordinates, as lightspeed places them
    (`lightspeed.axis_x`): numbers as floats, dates and date-times as days
    since 1970-01-01 UTC (a date at its start); no value as None. What an
    axis may place is the format's rule, checked by figo."""
    if values.dtype.kind in "iub":
        return [float(value) for value in values.tolist()]
    if values.dtype.kind == "f":
        return [value if math.isfinite(value) else None for value in values.tolist()]
    if values.dtype.kind == "M":
        unit, per_day = ("D", 1) if np.datetime_data(values.dtype)[0] == "D" else ("ns", 86_400e9)
        counts = values.astype(f"datetime64[{unit}]").view(np.int64)
        missing = counts == np.iinfo(np.int64).min
        days = counts / per_day
        return [None if gone else float(value) for value, gone in zip(days.tolist(), missing.tolist())]
    raise ValueError(f"values of type {values.dtype} are not placed on an axis: only numbers, dates and times are")


_MONTH = re.compile(r"(\d{4})-(\d\d)")


def month_ordinals(values: Sequence[Any], name: str) -> list[float | None]:
    """A column of calendar months ("2024-01") placed as a monthly calendar
    axis places them: months since January 1970. Other periods are placed
    only as a table's x column."""
    placed: list[float | None] = []
    for value in values:
        if value is None:
            placed.append(None)
            continue
        found = _MONTH.fullmatch(str(value))
        if found is None:
            raise ValueError(f"column {name!r} holds the period {value!r}: a column of periods other than the "
                                 "table's x is placed only when it holds months (2024-01)")
        placed.append(float((int(found.group(1)) - 1970) * 12 + int(found.group(2)) - 1))
    return placed


def python_values(values: np.ndarray) -> list[Any]:
    """Values as Python's: floats (NaN as None), ints, bools, strings,
    `date`s and aware `datetime`s (NaT as None)."""
    if values.dtype.kind == "f":
        return [None if math.isnan(value) else value for value in values.tolist()]
    if values.dtype.kind == "M":
        unit = np.datetime_data(values.dtype)[0]
        if unit == "D":
            return [None if np.isnat(value) else value.astype(object) for value in values]
        out = []
        for value in values.astype("datetime64[ns]").view(np.int64).tolist():
            if value == np.iinfo(np.int64).min:
                out.append(None)
            else:
                seconds, nanoseconds = divmod(value, 1_000_000_000)
                out.append(_datetime.datetime.fromtimestamp(seconds, _datetime.timezone.utc)
                           + _datetime.timedelta(microseconds=nanoseconds // 1000))
        return out
    return values.tolist()


def column_cells(values: np.ndarray, column: ss.Column) -> list[Any]:
    """A column's values as a reader sees them: booleans as booleans, a
    category held as codes as its labels, the rest as `python_values`."""
    cells = python_values(values)
    if column.dtype in ("integer", "natural") and values.dtype.kind == "f":
        return [None if cell is None else int(cell) for cell in cells]
    if column.dtype == "boolean":
        return [None if cell is None else bool(cell) for cell in cells]
    if column.categories is not None:
        return [None if cell is None else column.categories.get(int(cell), str(cell)) for cell in cells]
    return cells


__all__ = [
    "MAX_ARTIST_ROWS", "ColumnValues", "CsvColumn", "Dataset", "TableData", "as_dataset", "column", "column_cells",
    "column_coordinates", "column_of", "csv_dataset", "load_spec", "python_values", "read_dataset", "read_table",
    "save_dataset", "write_dataset",
]
