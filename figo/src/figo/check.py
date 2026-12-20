"""Checking a document against its datasets (doc/figo-format.md, section 13).

Given a recording (`ss.RecordingSpec`) for each dataset, every rule that
names data is checked: the recording is the one listed (`dataSha256`); every
column is one of it, the columns of one artist, table or map's points in one
table; row and cell limits; what each axis places; images. Values are not
read: a value that does not fit when drawn is the renderer's error.
"""

from __future__ import annotations

from typing import Iterable, Mapping

import seriessource as ss

from . import model as m
from . import rules
from .errors import DataError
from .rules import join

# line, scatter and stem artists read their columns whole: above this many
# rows a column is drawn with a timeSeries artist.
MAX_ARTIST_ROWS = 1_000_000
# An image is read whole when drawn: 4,096 × 4,096 cells at most.
MAX_IMAGE_CELLS = 16_777_216

NUMBER_TYPES = ("integer", "natural", "double", "boolean")
TIME_TYPES = ("datetime", "date", "calendarPeriod")
CATEGORY_TYPES = ("text", "category", "boolean")


def check(package: m.FigurePackage, recordings: Iterable[ss.RecordingSpec]) -> None:
    """Checks `package` against `recordings`, a list with a recording for
    each of its datasets (held and referenced; others are ignored, as a
    report holds many), each found by its id. DataError naming the place of
    the first rule broken; FormatError if the document itself breaks one;
    ValueError for two recordings of one id."""
    _check(package, by_id(recordings), partial=False)


def by_id(recordings: Iterable[ss.RecordingSpec]) -> dict[str, ss.RecordingSpec]:
    """`recordings`, a list of `ss.RecordingSpec`, by id; TypeError for
    anything else, ValueError for two of one id."""
    if isinstance(recordings, (Mapping, str, ss.RecordingSpec)):
        raise TypeError(f"recordings is a list of ss.RecordingSpec, each found by its id, not "
                        f"{type(recordings).__name__}")
    found: dict[str, ss.RecordingSpec] = {}
    for spec in recordings:
        if not isinstance(spec, ss.RecordingSpec):
            raise TypeError(f"recordings is a list of ss.RecordingSpec, not of {type(spec).__name__}")
        if spec.id in found:
            raise ValueError(f"two recordings of id {spec.id!r} are given: give one")
        found[spec.id] = spec
    return found


def _check(package: m.FigurePackage, recordings: Mapping[str, ss.RecordingSpec], *, partial: bool,
           validated: bool = False) -> None:
    """`check` of `recordings` by id (`partial`: of what is drawn from the
    held datasets only, what a package opened alone can be checked for);
    `validated` when `package` has
    just been checked against the format (by `loads` or `dumps`)."""
    if not isinstance(package, m.FigurePackage):
        raise TypeError(f"a figure package is a figo.FigurePackage, not {type(package).__name__}")
    if not validated:
        rules.validate(package)
    found: dict[str, ss.RecordingSpec] = {}
    for index, dataset in enumerate(package.datasets):
        spec = recordings.get(dataset.id)
        where = f"datasets[{index}]"
        if spec is None:
            if partial and isinstance(dataset, m.ReferencedDataset):
                continue
            raise DataError(where, f"no recording {dataset.id!r} was given, and the figure draws it")
        if spec.id != dataset.id:  # a held dataset's .ssrec, opened
            raise DataError(where, f"the recording given for {dataset.id!r} is {spec.id!r}")
        if spec.data_sha256() != dataset.data_sha256:
            raise DataError(join(where, "dataSha256"),
                            f"recording {dataset.id!r} is not the data the figure was drawn from (its dataSha256 is "
                            f"{spec.data_sha256()}): one of the two is stale")
        found[dataset.id] = spec
    for path, panel, artist in rules.artists(package):
        spec = found.get(artist.data)
        if spec is not None:
            _Artist(spec, panel, artist, path).check()
    table = package.figure.table
    if table is not None and table.data in found:
        _table(found[table.data], table, "figure.table")
    if package.figure.map is not None:
        for number, points in enumerate(package.figure.map.points):
            spec = found.get(points.data)
            if spec is not None:
                _points(spec, points, f"figure.map.points[{number}]")


def _column(spec: ss.RecordingSpec, name: str, path: str) -> tuple[ss.Table, ss.Column]:
    try:
        table = spec.table_of(name)
    except KeyError:
        if name in spec.images.names():
            raise DataError(path, f"{name!r} is an image of dataset {spec.id!r}, not a column: an image artist "
                                  "draws it") from None
        raise DataError(path, f"dataset {spec.id!r} has no column {name!r}") from None
    return table, table.columns[name]


def _one_table(spec: ss.RecordingSpec, named: list[tuple[str, str]], path: str) -> ss.Table:
    """The one table holding every column of `named` ((field, column) pairs)."""
    for field, name in named:
        _column(spec, name, join(path, field))
    try:
        return spec.table_of(*(name for _, name in named))
    except ss.SpecError as error:
        raise DataError(path, f"dataset {spec.id!r}: {error}; the columns drawn together are in one "
                              "table") from None


def _rows(table: ss.Table, spec: ss.RecordingSpec, path: str) -> int:
    if table.row_count is None:
        raise DataError(path, f"dataset {spec.id!r}, table {table.name!r}: a part has no rowCount, so its rows "
                              "are not known; give a checked spec (spec.checked())")
    return table.row_count


def _axis_of_kind(kind: str) -> str:
    """The panel axis that places what `ss.axis_kind` says."""
    return "time" if kind in ("utc", "dates") else "continuous"


def _place(column: ss.Column, axis: m.Axis, path: str, spec: ss.RecordingSpec) -> None:
    """A column placed on a continuous axis is a number, on a time axis a
    moment or a day; a discrete axis places any column's values as text."""
    if isinstance(axis, m.DiscreteAxis):
        return
    fits = NUMBER_TYPES if isinstance(axis, m.ContinuousAxis) else TIME_TYPES
    if column.dtype not in fits:
        goes = "a discrete" if column.dtype in ("text", "category") else (
            "a time" if column.dtype in TIME_TYPES else "a continuous")
        raise DataError(path, f"column {column.name!r} of dataset {spec.id!r} is {column.dtype}, and a {axis.KIND} "
                              f"axis places {'numbers' if axis.KIND == 'continuous' else 'moments and days'}: it "
                              f"goes on {goes} axis")


class _Artist:
    def __init__(self, spec: ss.RecordingSpec, panel: m.Panel, artist: m.Artist, path: str) -> None:
        self.spec, self.panel, self.artist, self.path = spec, panel, artist, path

    def check(self) -> None:
        if isinstance(self.artist, m.Image):
            self._image()
        else:
            self._columns()

    def _columns(self) -> None:
        spec, panel, artist, path = self.spec, self.panel, self.artist, self.path
        named = [("y", artist.y)]
        for field, name in (("x", "x"), ("colorBy", "color_by"), ("sizeBy", "size_by")):
            value = getattr(artist, name, None)
            if value is not None:
                named.append((field, value))
        table = _one_table(spec, named, path)
        if isinstance(artist, (m.Line, m.Scatter, m.Stem)):
            rows = _rows(table, spec, path)
            if rows > MAX_ARTIST_ROWS:
                raise DataError(path, f"draws dataset {spec.id!r}, whose table {table.name!r} has {rows:,} rows: a "
                                      f"{artist.KIND} artist reads at most {MAX_ARTIST_ROWS:,}; draw it with a "
                                      "timeSeries artist")
        _place(table.columns[artist.y], panel.y, join(path, "y"), spec)
        x = getattr(artist, "x", None)
        if x is not None:
            _place(table.columns[x], panel.x, join(path, "x"), spec)
        elif not isinstance(panel.x, m.DiscreteAxis):
            self._table_x(table)
        if isinstance(artist, m.Scatter):
            if artist.size_by is not None:
                column = table.columns[artist.size_by]
                if column.dtype not in ("integer", "natural", "double"):
                    raise DataError(join(path, "sizeBy"), f"column {column.name!r} is {column.dtype}: a size is a "
                                                          "number")
            if artist.color_by is not None:
                column = table.columns[artist.color_by]
                if column.dtype in CATEGORY_TYPES:
                    if artist.colorbar is True or artist.color_label is not None:
                        raise DataError(join(path, "colorbar" if artist.colorbar else "colorLabel"),
                                        f"colorBy {column.name!r} is {column.dtype}, coloured one colour a "
                                        "category: there is no colour bar")
                elif column.dtype not in NUMBER_TYPES:
                    raise DataError(join(path, "colorBy"), f"column {column.name!r} is {column.dtype}: colour is "
                                                           "by numbers, text or categories")

    def _table_x(self, table: ss.Table) -> None:
        """An artist without `x` (and every timeSeries) is drawn against the
        table's x column, or the row number from 0 in a table without one."""
        kind = ss.axis_kind(table)
        wanted = _axis_of_kind(kind)
        axis = self.panel.x
        if axis.KIND == wanted:
            return
        if axis.KIND == "time":
            said = "has no x column" if table.x is None else f"x column {table.x!r} is {kind}"
            raise DataError(self.path, f"draws against the panel's time axis, but table {table.name!r} of dataset "
                                       f"{self.spec.id!r} {said}: a time axis places moments and days. Use a "
                                       "continuous axis, with the time unit in its label")
        raise DataError(self.path, f"draws against the panel's continuous axis, but table {table.name!r} of "
                                   f"dataset {self.spec.id!r} has x column {table.x!r} of moments or days ({kind}): "
                                   "draw it on a time axis")

    def _image(self) -> None:
        spec, panel, artist, path = self.spec, self.panel, self.artist, self.path
        assert isinstance(artist, m.Image)
        try:
            image = spec.images[artist.image]
        except KeyError:
            try:
                spec.table_of(artist.image)
            except KeyError:
                raise DataError(join(path, "image"), f"dataset {spec.id!r} has no image {artist.image!r}") from None
            raise DataError(join(path, "image"), f"{artist.image!r} is a column of dataset {spec.id!r}, not an "
                                                 "image: a line, scatter, stem or timeSeries artist draws it") from None
        if image.values.shape is None:
            raise DataError(path, f"image {image.name!r} of dataset {spec.id!r} has no shape: give a checked spec "
                                  "(spec.checked())")
        rows, columns = image.values.shape
        if rows * columns > MAX_IMAGE_CELLS:
            raise DataError(path, f"image {image.name!r} of dataset {spec.id!r} has {rows:,} × {columns:,} = "
                                  f"{rows * columns:,} cells, more than {MAX_IMAGE_CELLS:,}: crop or downsample it "
                                  "before writing it; images this large wait for tiles")
        for name, image_axis, said in (("x", image.column_axis, "column"), ("y", image.row_axis, "row")):
            kind = ss.axis_kind(image_axis)
            wanted = _axis_of_kind(kind)
            axis = getattr(panel, name)
            if axis.KIND != wanted:
                raise DataError(path, f"image {image.name!r}'s {said} axis is {kind}, which goes on a {wanted} "
                                      f"axis, and the panel's {name} axis is {axis.KIND} (columns go across, rows up)")
        if image.dtype == "category":
            count = len(image.categories)
            if artist.colormap not in m.CATEGORY_COLORMAPS:
                raise DataError(join(path, "colormap"), f"image {image.name!r} is a category image: its colormap is "
                                                        "tab10 (10 categories at most) or tab20 (20)")
            limit = 10 if artist.colormap == "tab10" else 20
            if count > limit:
                raise DataError(join(path, "colormap"), f"image {image.name!r} has {count} categories, more than "
                                                        f"{artist.colormap} has colours ({limit})")
            for name in ("vmin", "vmax"):
                if getattr(artist, name) is not None:
                    raise DataError(join(path, name), f"image {image.name!r} is a category image, coloured one "
                                                      "colour a category: it has no vmin or vmax")
            if artist.scale == "log":
                raise DataError(join(path, "scale"), f"image {image.name!r} is a category image: it has no log scale")
        elif artist.colormap in m.CATEGORY_COLORMAPS:
            raise DataError(join(path, "colormap"), f"{artist.colormap} colours a category image, and image "
                                                    f"{image.name!r} is {image.dtype}")
        if artist.aspect == "equal":
            row, column = image.row_axis, image.column_axis
            if not (row.dtype == column.dtype == "double" and row.unit == column.unit):
                raise DataError(join(path, "aspect"), f"'equal' needs both of image {image.name!r}'s axes in one unit "
                                                      f"(its rows are {_unit(row)}, its columns {_unit(column)})")


def _unit(axis: ss.ImageAxis) -> str:
    if axis.dtype == "datetime":
        return "moments"
    return f"in {axis.unit}" if axis.unit is not None else "without a unit"


def _table(spec: ss.RecordingSpec, table: m.Table, path: str) -> None:
    if table.table is not None:
        try:
            shown = spec.tables[table.table]
        except KeyError:
            raise DataError(join(path, "table"), f"dataset {spec.id!r} has no table {table.table!r}") from None
    elif len(spec.tables) == 1:
        shown = spec.tables[0]
    else:
        raise DataError(path, f"dataset {spec.id!r} has {len(spec.tables)} tables: name the one shown (table)")
    names = shown.columns.names()
    for index, column in enumerate(table.columns or ()):
        if column not in names:
            raise DataError(f"{path}.columns[{index}]", f"{column!r} is not a column of table {shown.name!r} of "
                                                        f"dataset {spec.id!r}")
    for index, column_format in enumerate(table.column_formats):
        if column_format.column not in names:
            raise DataError(f"{path}.columnFormats[{index}].column", f"{column_format.column!r} is not a column of "
                                                                     f"table {shown.name!r} of dataset {spec.id!r}")


def _points(spec: ss.RecordingSpec, points: m.MapPoints, path: str) -> None:
    named = [("longitude", points.longitude), ("latitude", points.latitude)]
    named += [(field, value) for field, value in (("colorBy", points.color_by), ("sizeBy", points.size_by))
              if value is not None]
    table = _one_table(spec, named, path)
    for field, name in named:
        if field != "colorBy" and table.columns[name].dtype not in ("integer", "natural", "double"):
            raise DataError(join(path, field), f"column {name!r} is {table.columns[name].dtype}: a map places and "
                                               "sizes numbers")


__all__ = ["MAX_ARTIST_ROWS", "MAX_IMAGE_CELLS", "check"]
