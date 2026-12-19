"""What drawing reads, and nothing that draws: no matplotlib here.

A `Source` holds figures (`pfig.FigurePackage`s, by id), the seriessource
recordings they draw (by id), the files their maps draw (by their path in
a package) and the text they are set in. It reads what an artist draws -
`table` (columns, read whole, once), `plot_series` (an artist's points),
`table_preview` (a table figure's cells) - for `pfig.mpl.draw`, and for any
viewer that shows the same figures another way.

Also here: `CategoryAxis` (the categories of a discrete axis, numbered),
`figure_aspect` and `figure_width_px` (how big a figure is drawn), and a
table figure's formats, widths and styles (`table_view_*`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from threading import RLock
from time import perf_counter
from typing import Any, Mapping, Sequence

import pfig
import seriessource as ss

from .data import MAX_ARTIST_ROWS, TableData, blank_invalid, column_cells, column_coordinates, read_table

MM_PER_INCH = 25.4


class NoTiming:
    """A timing probe that records nothing: what `Source.timing` is unless
    the caller gives one (`start()`, then `log(label, start, fields)`)."""

    def start(self) -> float:
        return perf_counter()

    def log(self, label: str, start_time: float, fields: Sequence[tuple[str, object]] = ()) -> None:
        return None


@dataclass(frozen=True)
class PlotSeries:
    label: str
    points: list[tuple[float, float]]
    sizes: list[float] | None = None
    size_label: str | None = None
    colors: list[Any] | None = None
    color_kind: str | None = None
    color_label: str | None = None


def _category_or_none(value: Any) -> str | None:
    """A value on a discrete axis as its category, or None when it is missing."""
    return None if value is None or value == "" else str(value)


class CategoryError(ValueError):
    """A value drawn on a discrete axis is not one of the categories it declares."""


class CategoryAxis:
    """The categories of one discrete axis, numbered 0, 1, 2... in order.

    One is shared by every artist on the axes, so a category has the same
    place whichever artist draws it. An axis that declares its categories
    fixes them, and a value outside them is an error; otherwise a category
    is numbered when it first appears.
    """

    def __init__(self, axis: pfig.DiscreteAxis) -> None:
        declared = list(axis.categories) if axis.categories else None
        self.axis_label: str | None = axis.label
        self.categories: list[str] = list(declared) if declared is not None else []
        self.fixed = declared is not None
        self._index = {category: index for index, category in enumerate(self.categories)}

    @classmethod
    def for_axis(cls, axis: pfig.Axis) -> "CategoryAxis | None":
        return cls(axis) if isinstance(axis, pfig.DiscreteAxis) else None

    def coordinate(self, value: Any) -> float | None:
        if value is None or value == "":
            return None
        category = str(value)
        index = self._index.get(category)
        if index is None:
            if self.fixed:
                raise CategoryError(
                    f"Value {category!r} is not one of the categories of discrete axis {self.axis_label!r}: {self.categories!r}"
                )
            index = self._index[category] = len(self.categories)
            self.categories.append(category)
        return float(index)

    def label(self, coordinate: float) -> str | None:
        index = round(coordinate)
        return self.categories[index] if 0 <= index < len(self.categories) else None


@dataclass(frozen=True)
class TablePreview:
    title: str
    columns: list[str]
    rows: list[list[str]]
    total_rows: int
    truncated: bool
    column_kinds: list[str]
    # What each column is headed with: its label and unit where the dataset
    # declares them, else its name. `columns` stays the names, which is what
    # a ColumnFormat or a column filter refers to.
    headers: list[str] = field(default_factory=list)
    # Why there are no rows, when the dataset's data is at a URL and has not
    # been downloaded; None otherwise.
    unavailable: str | None = None


_NUMERIC_DTYPES = {"integer", "natural", "double"}


def _column_header(column: ss.Column) -> str:
    """A column as a table heads it: its label (else name) and unit."""
    header = column.label or column.name
    return f"{header} ({column.unit})" if column.unit else header


def _blanked(spec: ss.RecordingSpec, column: ss.ColumnReader, start: int, end: int) -> Any:
    """Rows start:end of a column (by table position), a row whose status is not valid made no value."""
    codes = None if column.status is None else column.status.read(start, end)
    return blank_invalid(spec, column.read(start, end), codes)


def _with_status_labels(cells: list[Any], status: Any, spec: ss.RecordingSpec) -> list[Any]:
    """An absent row shows why (its status code's label); a skipped one is
    empty, as no value was expected."""
    if status is None:
        return cells
    labels = {code.code: code.label for code in spec.status_codes or () if code.meaning == "absent"}
    if not labels:
        return cells
    return [labels.get(int(code), cell) for cell, code in zip(cells, status)]


def _format_cell(value: Any, format_spec: str | None = None) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if format_spec:
        try:
            return format(value, format_spec)
        except (ValueError, TypeError) as error:
            raise ValueError(f"cannot write {value!r} with the format {format_spec!r}: {error}") from None
    return str(value)


def _normalize_columns_filter(column: str | Sequence[str] | None) -> list[str] | None:
    if column is None:
        return None
    if isinstance(column, str):
        return [column]
    return list(column)


def _column_format(table: pfig.Table | None, column_name: str) -> pfig.ColumnFormat | None:
    if table is not None:
        for column_format in table.column_formats:
            if column_format.column == column_name:
                return column_format
    return None


def table_view_column_formats(table: pfig.Table | None) -> dict[str, str]:
    """Each column's format spec, by column, where the table gives one."""
    if table is None:
        return {}
    return {item.column: item.format for item in table.column_formats if item.format is not None}


DEFAULT_TABLE_ROW_LIMIT = 2000


def table_view_row_limit(table: pfig.Table | None) -> int:
    if table is None or table.row_limit is None:
        return DEFAULT_TABLE_ROW_LIMIT
    return int(table.row_limit)


def table_view_column_width(table: pfig.Table | None, column_name: str) -> tuple[str, float | None]:
    """A column's width as ("auto", None), ("mm", millimetres) or ("share", share)."""

    column_format = _column_format(table, column_name)
    width = None if column_format is None else column_format.width
    if isinstance(width, pfig.Millimetres):
        return ("mm", float(width.value))
    if isinstance(width, pfig.Share):
        return ("share", float(width.value))
    return ("auto", None)


def table_view_column_alignment(table: pfig.Table | None, preview: TablePreview, column_index: int) -> str:
    """"left", "center" or "right": as the table says, else numbers right and text left."""
    column_format = _column_format(table, preview.columns[column_index])
    if column_format is not None and column_format.alignment is not None:
        return column_format.alignment
    return "right" if preview.column_kinds[column_index] == "numeric" else "left"


def table_view_header_styles(table: pfig.Table | None) -> set[str]:
    """The header row's styles: "bold", "italic"."""
    return set() if table is None else set(table.header_style)


def table_view_cell_styles(table: pfig.Table | None, row_index: int, column_index: int) -> set[str]:
    """One cell's styles ("bold", "italic"): those of every cell style that selects it."""
    if table is None:
        return set()
    styles: set[str] = set()
    for rule in table.cell_styles:
        if (rule.row is None or rule.row == row_index) and (rule.column is None or rule.column == column_index):
            styles.update(rule.styles)
    return styles


# A single panel renders at this height:width; each further stacked panel adds
# a little less than a whole one, since the panels share one x-axis strip.
FIGURE_PANEL_ASPECT = 0.58
FIGURE_EXTRA_PANEL_ASPECT = 0.47


def figure_aspect(figure: pfig.Figure | None) -> float:
    """Height as a fraction of width for a figure.

    The figure's own `size.aspect` when it gives one; otherwise from how many
    panels it stacks.
    """
    if figure is None:
        return FIGURE_PANEL_ASPECT
    if figure.size is not None and figure.size.aspect is not None:
        return float(figure.size.aspect)
    panels = sum(1 for panel in figure.panels if panel.frame is None)
    return FIGURE_PANEL_ASPECT + FIGURE_EXTRA_PANEL_ASPECT * max(0, panels - 1)


def figure_width_px(figure: pfig.Figure | None, column_px: int, dots_per_inch: float) -> int:
    """The pixels a figure is drawn across, within a column `column_px` wide.

    `size.width` in millimetres is a physical width, resolved at the
    resolution the column is laid out at; in percent it is of the column.
    Neither exceeds the column; without one the figure fills it.
    """
    width = None if figure is None or figure.size is None else figure.size.width
    if width is None:
        return column_px
    if isinstance(width, pfig.Millimetres):
        pixels = int(round(float(width.value) / MM_PER_INCH * dots_per_inch))
    else:
        pixels = int(round(column_px * float(width.value) / 100.0))
    return max(1, min(column_px, pixels))


def axis_label(axis: pfig.Axis) -> str:
    """An axis's label, with its unit (a continuous axis's) after it."""
    label = axis.label or ""
    unit = axis.unit if isinstance(axis, pfig.ContinuousAxis) else None
    return f"{label} ({unit})" if unit else label


def axis_scale(axis: pfig.Axis) -> str:
    """"log" or "linear"."""
    return "log" if isinstance(axis, pfig.ContinuousAxis) and axis.scale == "log" else "linear"


def to_float(value: Any) -> float | None:
    if value in {None, ""}:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result



class Source:
    """Figures and the recordings they draw, read for drawing.

    `figures` are `pfig.FigurePackage`s by id; `recordings` seriessource
    `RecordingSpec`s by id (each figure's held and referenced datasets);
    `files` the files map layers draw, by their path in a package. `text`
    is what the figures' text is set in (`pfig.mpl.FigureText`), matplotlib's
    own by default. Each table is read once (`table`), from any thread.

    `timing` (`start()`, `log(...)`) is told how long reads take;
    `cache_progress`, when set, is called as (dataset_id, column, rows_done,
    rows) while a large series' pyramids are built; `debug_ui` shows
    lightspeed's badge on each large series.
    """

    def __init__(
        self,
        figures: Mapping[str, pfig.FigurePackage],
        recordings: Mapping[str, ss.RecordingSpec],
        *,
        files: Mapping[str, bytes] | None = None,
        text: Any = None,
        timing: Any = None,
    ) -> None:
        self._set_up_source(figures, recordings, files=files, text=text, timing=timing)

    def _set_up_source(
        self,
        figures: Mapping[str, pfig.FigurePackage],
        recordings: Mapping[str, ss.RecordingSpec],
        *,
        files: Mapping[str, bytes] | None = None,
        text: Any = None,
        timing: Any = None,
    ) -> None:
        self.timing = timing if timing is not None else NoTiming()
        self.debug_ui = False
        self.cache_progress: Any = None
        self._files = dict(files or {})
        self._figure_text = text
        # The datasets, seriessource RecordingSpecs by id: values are read when first drawn.
        self.datasets: dict[str, ss.RecordingSpec] = dict(recordings)
        # Each figure as pfig's model: its document, with its views and the
        # parameters it uses. What the renderers draw.
        self.figures: dict[str, pfig.FigurePackage] = dict(figures)
        # Each view, by id, with the figure it is of.
        self.views: dict[str, tuple[str, pfig.View]] = {
            view.id: (figure_id, view) for figure_id, figure in self.figures.items() for view in figure.views
        }
        # The control parameters, by id: each is one value, shared by every
        # figure that uses it.
        self.control_parameters: dict[str, pfig.Parameter] = {
            parameter.id: parameter for figure in self.figures.values() for parameter in figure.parameters
        }
        self.control_parameter_values = {
            control_parameter_id: self._default_control_parameter_value(control_parameter)
            for control_parameter_id, control_parameter in self.control_parameters.items()
        }
        # Columns read, by (dataset id, columns, with x): read once each.
        self._tables: dict[tuple[str, tuple[str, ...], bool], TableData] = {}
        self._tables_lock = RLock()

    def figure_text(self) -> Any:
        """What the figures' text is set in: the `text` given, else matplotlib's own (`FigureText.default()`)."""
        if self._figure_text is None:
            from .text import FigureText

            self._figure_text = FigureText.default()
        return self._figure_text

    def dataset(self, dataset_id: str) -> ss.RecordingSpec:
        spec = self.datasets.get(dataset_id)
        if spec is None:
            raise KeyError(f"Unknown dataset {dataset_id!r}")
        return spec

    def _default_control_parameter_value(self, control_parameter: pfig.Parameter) -> str | int | float:
        if isinstance(control_parameter, pfig.DiscreteParameter):
            return control_parameter.default
        if isinstance(control_parameter, pfig.IntegerParameter):
            return int(control_parameter.default)
        return float(control_parameter.default)

    def read_text(self, path: str) -> str:
        """One of the `files` (a map layer's), by its path in a package, as text."""
        return self._files[path].decode("utf-8")

    def table(self, dataset_id: str, columns: Sequence[str], *, x: bool = False, what: str = "") -> TableData:
        """Columns of one table of a dataset, read whole (at most
        `MAX_ARTIST_ROWS` rows), with each row's x when asked; read once."""
        key = (dataset_id, tuple(columns), x)
        with self._tables_lock:
            found = self._tables.get(key)
            if found is None:
                start_time = self.timing.start()
                try:
                    found = read_table(self.dataset(dataset_id), columns, x=x, max_rows=MAX_ARTIST_ROWS, what=what)
                except ss.NotDownloaded:
                    raise
                except ss.Error as error:
                    # Shown in the figure's place: say which dataset.
                    raise ValueError(f"{dataset_id}: {error}") from error
                self._tables[key] = found
                self.timing.log("data.read", start_time, [("dataset", dataset_id), ("rows", found.rows)])
            return found

    def table_view_preview(self, table: pfig.Table) -> TablePreview:
        """What a table figure shows: its columns (those it names, else every
        column of the table it names, else of its dataset's first), rows and
        formats."""
        columns = table.columns
        if columns is None and table.table is not None:
            columns = self.dataset(table.data).table(table.table).columns.names()
        return self.table_preview(
            table.data,
            None if columns is None else list(columns),
            limit=table_view_row_limit(table),
            column_formats=table_view_column_formats(table),
        )

    def table_preview(
        self,
        dataset_id: str,
        column: str | Sequence[str] | None,
        *,
        limit: int = 2000,
        column_formats: dict[str, str] | None = None,
    ) -> TablePreview:
        """The first `limit` rows of a dataset's columns (all of its first
        table's, or `column`), for a table view. A `url` file not downloaded
        leaves it without rows, saying why (`unavailable`)."""
        spec = self.dataset(dataset_id)
        columns_filter = _normalize_columns_filter(column)
        if columns_filter is not None and len(columns_filter) == 1:
            title = f"{dataset_id}['{columns_filter[0]}']"
        else:
            title = spec.title or dataset_id
        names = columns_filter if columns_filter is not None else spec.tables[0].columns.names()
        table = spec.table_of(*names)
        schemas = [table.columns[name] for name in names]
        unavailable: str | None = None
        try:
            data = read_table(spec, names, limit=limit)
            total_rows = table.row_count
        except ss.NotDownloaded as error:
            data, total_rows, unavailable = None, 0, str(error)
        rows: list[list[Any]] = []
        if data is not None:
            cells = [_with_status_labels(column_cells(data.values[name], schema), data.status[name], spec)
                     for name, schema in zip(names, schemas)]
            rows = [list(row) for row in zip(*cells)]
        columns = list(names)
        kinds = ["numeric" if schema.dtype in _NUMERIC_DTYPES else "text" for schema in schemas]
        headers = [_column_header(schema) for schema in schemas]
        column_formats = column_formats or {}
        return TablePreview(
            title=title,
            columns=columns,
            rows=[[_format_cell(value, column_formats.get(columns[index])) for index, value in enumerate(row)] for row in rows],
            total_rows=total_rows,
            truncated=total_rows > len(rows),
            column_kinds=kinds,
            headers=headers,
            unavailable=unavailable,
        )

    def plot_series(
        self,
        artist: pfig.Line | pfig.Scatter | pfig.Stem,
        *,
        x_categories: CategoryAxis | None = None,
        y_categories: CategoryAxis | None = None,
    ) -> PlotSeries:
        """The points an artist draws, its columns read from one table. On a
        discrete axis, given its `CategoryAxis`, each value becomes its
        category's number. A line breaks (a point of NaNs) where the table's
        part does not join the one before."""
        start_time = self.timing.start()
        dataset_id, y_column = artist.data, artist.y
        x_column = artist.x
        size_column = getattr(artist, "size_by", None)
        color_column = getattr(artist, "color_by", None)
        # One table of one dataset: the package was checked when opened.
        named = [column for column in (x_column, size_column, color_column) if column is not None]
        data = self.table(dataset_id, [y_column, *named], x=True, what=f"{dataset_id}['{y_column}']: ")
        spec_table = data.table

        def cells(name: str) -> list[Any]:
            return column_cells(data.values[name], spec_table.columns[name])

        # On a discrete axis a value stays text until its point is known to
        # be drawn, so a row left out never numbers (or refuses) a category:
        if y_categories is not None:
            y_values = [_category_or_none(value) for value in cells(y_column)]
        else:
            y_values = data.coordinates(y_column)

        # x is a column the artist names (any column: a scatter or a phase
        # plot), or the table's x (positions for a table without one).
        if x_column is not None:
            if x_categories is None:
                x_values = data.coordinates(x_column)
            else:
                x_values = [_category_or_none(value) for value in cells(x_column)]
        else:
            assert data.x is not None
            x_values = column_coordinates(data.x)
            if x_categories is not None:
                x_values = [_category_or_none(value) for value in x_values]

        size_values: list[float | None] | None = None
        if size_column is not None:
            size_values = data.coordinates(size_column)

        color_values: list[Any | None] | None = None
        color_kind: str | None = None
        color_label: str | None = None
        if color_column is not None:
            raw_color_values = cells(color_column)
            given_label = getattr(artist, "color_label", None)
            color_label = given_label if given_label is not None else color_column
            if spec_table.columns[color_column].dtype in _NUMERIC_DTYPES:
                color_kind = "continuous"
                color_values = data.coordinates(color_column)
            else:
                color_kind = "categorical"
                color_values = [str(value) if value is not None else None for value in raw_color_values]

        breaks = set(data.breaks) if isinstance(artist, pfig.Line) else set()
        points = []
        sizes = [] if size_values is not None else None
        colors = [] if color_values is not None else None
        for index in range(data.rows):
            x = x_values[index]
            y = y_values[index]
            if index in breaks and points:
                points.append((math.nan, math.nan))
            if x is not None and y is not None:
                if x_categories is not None:
                    x = x_categories.coordinate(x)
                if y_categories is not None:
                    y = y_categories.coordinate(y)
                points.append((x, y))
                if sizes is not None:
                    sizes.append(size_values[index] or 24.0)
                if colors is not None:
                    colors.append(color_values[index])
        series = PlotSeries(
            label=artist.label or y_column,
            points=points,
            sizes=sizes,
            size_label=size_column,
            colors=colors,
            color_kind=color_kind,
            color_label=color_label,
        )
        self.timing.log(
            "data.plot_series",
            start_time,
            [
                ("dataset", dataset_id),
                ("y", y_column),
                ("points", len(points)),
            ],
        )
        return series

    def figure_model(self, figure_id: str | None) -> pfig.Figure | None:
        """Figure `figure_id` (pfig's model), or None if there is no such figure."""
        package = self.figures.get(figure_id) if figure_id is not None else None
        return None if package is None else package.figure


__all__ = [
    "CategoryAxis", "CategoryError", "NoTiming", "PlotSeries", "Source", "TablePreview", "axis_label", "axis_scale",
    "figure_aspect", "figure_width_px", "table_view_cell_styles", "table_view_column_alignment",
    "table_view_column_formats", "table_view_column_width", "table_view_header_styles", "table_view_row_limit",
    "to_float",
]
