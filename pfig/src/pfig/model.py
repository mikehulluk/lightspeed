"""The format's objects, as plain frozen dataclasses (doc/pfig-format.md).

One class per object of the format. Field names are the format's in
snake_case (`share_group` is `shareGroup`). Every field is given by keyword.

- An optional field is `None` when it is not set, and takes the default the
  format gives; a field the writer did not set is never written.
- Lists are tuples (a list given is kept as a tuple). A list the format
  requires is written even when empty; an optional list (`decorations`,
  `header_style`, `cell_styles`) is written only when it holds something.
- Nothing here checks values: `pfig.dumps`, `pfig.write` and `pfig.loads`
  check the whole document and name the place of anything wrong
  (`figure.panels[0].artists[2].colormap`).

The annotations are the format's types: `codec` reads JSON by them and
`rules` checks values by them, so a field's type is said once, here.
"""

from __future__ import annotations

import calendar
import dataclasses
import datetime
import re
from dataclasses import dataclass
from typing import Annotated, Any, ClassVar, Literal

import seriessource as ss

# --- what a value must be, beyond its JSON type ----------------------------------


@dataclass(frozen=True)
class Rule:
    """A test of a value of the right type, and what the value is said to be when it fails."""

    test: Any
    text: str


TIME_PATTERN = re.compile(
    r"(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)(?:\.(\d{1,9}))?(Z|[+-]\d\d:\d\d)")

ID = Rule(ss.is_id, "an id: a letter or digit, then letters, digits, '.', '_' or '-'")
NON_EMPTY = Rule(lambda v: len(v) > 0, "not empty")
COLOUR = Rule(ss.is_color, "a colour: #rrggbb, #rrggbbaa or a CSS colour name")
SHA256 = Rule(ss.is_sha256, "64 lowercase hex digits")
POSITIVE = Rule(lambda v: v > 0, "greater than 0")
NOT_NEGATIVE = Rule(lambda v: v >= 0, "0 or more")
UNIT = Rule(lambda v: 0 <= v <= 1, "within 0..1")
_MAP_FILE = re.compile(r"maps/[A-Za-z0-9][A-Za-z0-9._-]*\.geojson")
MAP_FILE = Rule(lambda v: _MAP_FILE.fullmatch(v) is not None,
                "a GeoJSON file of the package: maps/<name>.geojson, the name a letter or digit, then letters, "
                "digits, '.', '_' or '-'")
AT_LEAST_1 = Rule(lambda v: v >= 1, "1 or more")
DISTINCT = Rule(lambda v: len(set(v)) == len(v), "without repeats")


def time_ns(text: str) -> int | None:
    """Nanoseconds since 1970 UTC of an ISO 8601 time with `Z` or an offset;
    None if `text` is not one."""
    found = TIME_PATTERN.fullmatch(text)
    if found is None:
        return None
    year, month, day, hour, minute, second = (int(found.group(n)) for n in range(1, 7))
    try:
        moment = datetime.datetime(year, month, day, hour, minute, second, tzinfo=datetime.timezone.utc)
    except ValueError:
        return None
    zone = found.group(8)
    offset = 0 if zone == "Z" else (1 if zone[0] == "+" else -1) * (int(zone[1:3]) * 3600 + int(zone[4:6]) * 60)
    if zone != "Z" and (int(zone[1:3]) > 23 or int(zone[4:6]) > 59):
        return None
    seconds = calendar.timegm(moment.timetuple()) - offset
    return seconds * 10**9 + int((found.group(7) or "").ljust(9, "0"))


TIME_RULE = Rule(lambda v: time_ns(v) is not None, "a time: ISO 8601 with Z or an offset, such as 2026-12-18T09:00:00Z, "
                           "to the nanosecond at most")

Text = str
NonEmptyText = Annotated[str, NON_EMPTY]
Id = Annotated[str, ID]
ColumnName = Annotated[str, NON_EMPTY]
Colour = Annotated[str, COLOUR]
Time = Annotated[str, TIME_RULE]
Sha256 = Annotated[str, SHA256]
MapFile = Annotated[str, MAP_FILE]
Number = float  # any finite JSON number: an int or a float
Positive = Annotated[float, POSITIVE]
NotNegative = Annotated[float, NOT_NEGATIVE]
Alpha = Annotated[float, UNIT]
Fraction = Annotated[float, UNIT]
Count = Annotated[int, AT_LEAST_1]
Index = Annotated[int, NOT_NEGATIVE]
Point = tuple[float, float]

# matplotlib's one-character marker codes, which every renderer draws.
MARKERS = (".", ",", "o", "v", "^", "<", ">", "1", "2", "3", "4", "8",
           "s", "p", "P", "*", "h", "H", "+", "x", "X", "D", "d", "|", "_")
Marker = Literal[MARKERS]  # type: ignore[valid-type]
MissingMarker = Literal["cross", "none"]
FontStyle = Literal["bold", "italic"]

# The colormaps every renderer draws the same, each also reversed (`_r`), and
# those of a category image, one colour a category in order.
COLORMAPS = tuple(name + suffix for name in ("viridis", "plasma", "inferno", "magma", "cividis", "gray", "Greys",
                                             "RdBu", "coolwarm", "PuOr", "BrBG", "twilight")
                  for suffix in ("", "_r"))
CATEGORY_COLORMAPS = ("tab10", "tab20")
Colormap = Literal[COLORMAPS + CATEGORY_COLORMAPS]  # type: ignore[valid-type]


def required_list() -> Any:
    """A list the format requires (it is always written), empty when not given."""
    return dataclasses.field(default=(), metadata={"required": True})


def bound_later() -> Any:
    """A field the format requires that may be left unset while the object
    is built: an artist's `data`, which whoever puts the artist in a panel
    binds (a builder, or capture, to the dataset its columns went into).
    Unset in a document, it is refused as missing."""
    return dataclasses.field(default=None, metadata={"required": True})


def optional_list() -> Any:
    """A list the format may leave out, written only when it holds something."""
    return dataclasses.field(default=())


class Model:
    """The base of every object: lists given are kept as tuples."""

    KIND: ClassVar[str | None] = None

    def __post_init__(self) -> None:
        for item in dataclasses.fields(self):
            value = getattr(self, item.name)
            if isinstance(value, list):
                object.__setattr__(self, item.name, tuple(value))


def _model(cls: type) -> type:
    return dataclass(frozen=True, kw_only=True)(cls)


# --- data ----------------------------------------------------------------------------


@_model
class HeldDataset(Model):
    """A recording the package holds, `datasets/<id>.ssrec`."""

    KIND = "held"
    id: Id
    data_sha256: Sha256

    @classmethod
    def of(cls, spec: ss.RecordingSpec) -> "HeldDataset":
        """The entry for `spec`: its id and its `dataSha256` (`spec.data_sha256()`)."""
        return cls(id=spec.id, data_sha256=spec.data_sha256())


@_model
class ReferencedDataset(Model):
    """A recording the figure draws and the package does not hold: whoever
    adds the figure must have one of that id with that `dataSha256`."""

    KIND = "referenced"
    id: Id
    data_sha256: Sha256

    @classmethod
    def of(cls, spec: ss.RecordingSpec) -> "ReferencedDataset":
        return cls(id=spec.id, data_sha256=spec.data_sha256())


Dataset = HeldDataset | ReferencedDataset

# --- ranges, axes ------------------------------------------------------------------


@_model
class NumberRange(Model):
    KIND = "number"
    lower: Number
    upper: Number


@_model
class TimeRange(Model):
    KIND = "time"
    start: Time
    end: Time


Range = NumberRange | TimeRange


@_model
class ContinuousAxis(Model):
    """Places numbers (elapsed time included, its unit in the label)."""

    KIND = "continuous"
    label: Text | None = None
    share_group: Id | None = None
    limits: NumberRange | None = None
    inverted: bool | None = None
    unit: Text | None = None
    scale: Literal["linear", "log"] | None = None


@_model
class TimeAxis(Model):
    """Places moments, and days."""

    KIND = "time"
    label: Text | None = None
    share_group: Id | None = None
    limits: TimeRange | None = None
    inverted: bool | None = None
    calendar: Literal["instant", "day", "month"] | None = None


@_model
class DiscreteAxis(Model):
    """Places any column's values as text."""

    KIND = "discrete"
    label: Text | None = None
    share_group: Id | None = None
    inverted: bool | None = None
    categories: Annotated[tuple[NonEmptyText, ...], NON_EMPTY, DISTINCT] | None = None


Axis = ContinuousAxis | TimeAxis | DiscreteAxis

# --- parameters ---------------------------------------------------------------------


@_model
class Option(Model):
    value: NonEmptyText
    label: Text


@_model
class DiscreteParameter(Model):
    KIND = "discrete"
    id: Id
    label: Text
    options: Annotated[tuple[Option, ...], NON_EMPTY]
    default: NonEmptyText


@_model
class IntegerParameter(Model):
    KIND = "integer"
    id: Id
    label: Text
    min: int
    max: int
    default: int


@_model
class FloatParameter(Model):
    KIND = "float"
    id: Id
    label: Text
    min: Number
    max: Number
    default: Number


Parameter = DiscreteParameter | IntegerParameter | FloatParameter


@_model
class VisibleWhen(Model):
    """Drawn only while `parameter` (discrete or integer) has the value `equals`."""

    parameter: Id
    equals: NonEmptyText | int


# --- artists ------------------------------------------------------------------------


@_model
class Fill(Model):
    color: Colour
    alpha: Alpha | None = None
    baseline: Number | None = None


@_model
class Line(Model):
    """A line through (x, y) in row order; at most 1,000,000 rows."""

    KIND = "line"
    data: Id = bound_later()
    y: ColumnName
    x: ColumnName | None = None
    label: Text | None = None
    visible_when: VisibleWhen | None = None
    color: Colour | None = None
    alpha: Alpha | None = None
    line_style: Literal["-", "--", "-.", ":", "none"] | None = None
    line_width: Positive | None = None
    draw_style: Literal["straight", "stepsPre", "stepsPost", "stepsMid"] | None = None
    marker: Marker | None = None
    missing_marker: MissingMarker | None = None
    fill: Fill | None = None


@_model
class Scatter(Model):
    """A marker at each (x, y), optionally coloured and sized by columns."""

    KIND = "scatter"
    data: Id = bound_later()
    y: ColumnName
    x: ColumnName | None = None
    label: Text | None = None
    visible_when: VisibleWhen | None = None
    color: Colour | None = None
    color_by: ColumnName | None = None
    colorbar: bool | None = None
    color_label: Text | None = None
    size_by: ColumnName | None = None
    size: Positive | None = None
    marker: Marker | None = None
    alpha: Alpha | None = None
    edge_color: Colour | None = None
    edge_width: NotNegative | None = None


@_model
class Stem(Model):
    KIND = "stem"
    data: Id = bound_later()
    y: ColumnName
    x: ColumnName | None = None
    label: Text | None = None
    visible_when: VisibleWhen | None = None
    baseline: Number | None = None
    color: Colour | None = None


@_model
class TimeSeries(Model):
    """A min/max envelope of `y` over the table's x column, of any size."""

    KIND = "timeSeries"
    data: Id = bound_later()
    y: ColumnName
    label: Text | None = None
    visible_when: VisibleWhen | None = None
    color: Colour | None = None
    fill_color: Colour | None = None
    fill_alpha: Alpha | None = None
    target_buckets: Count | None = None
    missing_marker: MissingMarker | None = None


@_model
class Image(Model):
    """An image of a recording (`images`), each cell coloured by its value:
    its columns across the panel's x, its rows up its y."""

    KIND = "image"
    data: Id = bound_later()
    image: ColumnName
    label: Text | None = None
    visible_when: VisibleWhen | None = None
    colormap: Colormap | None = None
    vmin: Number | None = None
    vmax: Number | None = None
    scale: Literal["linear", "log"] | None = None
    colorbar: bool | None = None
    color_label: Text | None = None
    interpolation: Literal["nearest", "auto"] | None = None
    aspect: Literal["auto", "equal"] | None = None
    alpha: Alpha | None = None
    missing_color: Colour | None = None


Artist = Line | Scatter | Stem | TimeSeries | Image

# --- decorations ---------------------------------------------------------------------


@_model
class XSpan(Model):
    """A vertical band over `range` on x; a dotted line when its bounds are equal."""

    KIND = "xSpan"
    range: Range
    label: Text | None = None
    color: Colour | None = None
    alpha: Alpha | None = None
    line_width: Positive | None = None


@_model
class YSpan(Model):
    KIND = "ySpan"
    range: Range
    label: Text | None = None
    color: Colour | None = None
    alpha: Alpha | None = None
    line_width: Positive | None = None


@_model
class Rect(Model):
    KIND = "rect"
    x_range: Range
    y_range: Range
    label: Text | None = None
    color: Colour | None = None
    alpha: Alpha | None = None


@_model
class Arrow(Model):
    """An arrow from `start` to `end` ([x, y], on continuous axes); a labelled point when they are equal."""

    KIND = "arrow"
    start: Point
    end: Point
    label: Text | None = None
    color: Colour | None = None
    label_at: Literal["start", "middle"] | None = None
    label_offset: Point | None = None


Decoration = XSpan | YSpan | Rect | Arrow

# --- the figure -------------------------------------------------------------------


@_model
class Millimetres(Model):
    KIND = "mm"
    value: Positive


@_model
class Percent(Model):
    KIND = "percent"
    value: Annotated[float, POSITIVE, Rule(lambda v: v <= 100, "at most 100")]


@_model
class Share(Model):
    KIND = "share"
    value: Positive


@_model
class Auto(Model):
    KIND = "auto"


@_model
class Size(Model):
    width: Millimetres | Percent | None = None
    aspect: Positive | None = None


@_model
class Frame(Model):
    """A panel's exact place, fractions of the figure."""

    left: Fraction
    bottom: Fraction
    width: Annotated[float, POSITIVE, UNIT]
    height: Annotated[float, POSITIVE, UNIT]


@_model
class Panel(Model):
    """One set of axes."""

    id: Id
    x: Axis
    y: Axis
    artists: tuple[Artist, ...] = required_list()
    decorations: tuple[Decoration, ...] = optional_list()
    title: Text | None = None
    caption: Text | None = None
    legend: bool | None = None
    height: Positive | None = None
    frame: Frame | None = None


@_model
class ColumnFormat(Model):
    column: ColumnName
    alignment: Literal["left", "center", "right"] | None = None
    format: NonEmptyText | None = None
    width: Auto | Millimetres | Share | None = None


@_model
class CellStyle(Model):
    styles: Annotated[tuple[FontStyle, ...], NON_EMPTY, DISTINCT]
    row: Index | None = None
    column: Index | None = None


@_model
class Table(Model):
    """A dataset's columns shown as rows of text."""

    data: Id
    title: Text | None = None
    caption: Text | None = None
    table: ColumnName | None = None
    columns: Annotated[tuple[ColumnName, ...], NON_EMPTY, DISTINCT] | None = None
    row_limit: Count | None = None
    column_formats: tuple[ColumnFormat, ...] = optional_list()
    header_style: Annotated[tuple[FontStyle, ...], DISTINCT] = optional_list()
    cell_styles: tuple[CellStyle, ...] = optional_list()


@_model
class MapLimits(Model):
    longitude_lower: Number
    longitude_upper: Number
    latitude_lower: Number
    latitude_upper: Number


@_model
class MapPoints(Model):
    data: Id
    longitude: ColumnName
    latitude: ColumnName
    label: Text | None = None
    color_by: ColumnName | None = None
    size_by: ColumnName | None = None


@_model
class GeoJsonLayer(Model):
    """Shapes from a GeoJSON file the package holds, drawn under the map's points."""

    KIND = "geoJson"
    file: MapFile
    label: Text | None = None
    fill: Colour | None = None
    stroke: Colour | None = None
    alpha: Alpha | None = None


MapLayer = GeoJsonLayer


@_model
class Map(Model):
    """GeoJSON layers and points of datasets over a longitude/latitude extent."""

    layers: tuple[MapLayer, ...] = optional_list()
    points: tuple[MapPoints, ...] = optional_list()
    title: Text | None = None
    caption: Text | None = None
    limits: MapLimits | None = None


@_model
class Dropdown(Model):
    """Sets a discrete parameter."""

    KIND = "dropdown"
    parameter: Id
    label: Text | None = None


@_model
class Slider(Model):
    """Sets an integer or float parameter."""

    KIND = "slider"
    parameter: Id
    label: Text | None = None


Control = Dropdown | Slider


@_model
class Form(Model):
    controls: Annotated[tuple[Control, ...], NON_EMPTY]
    title: Text | None = None
    caption: Text | None = None


@_model
class Figure(Model):
    id: Id
    title: NonEmptyText
    caption: Text | None = None
    size: Size | None = None
    panels: tuple[Panel, ...] = optional_list()
    table: Table | None = None
    map: Map | None = None
    forms: tuple[Form, ...] = required_list()


# --- views ----------------------------------------------------------------------------


@_model
class SetLimits(Model):
    KIND = "setLimits"
    panel: Id
    axis: Literal["x", "y"]
    range: Range


@_model
class AddDecoration(Model):
    KIND = "addDecoration"
    panel: Id
    decoration: Decoration


Action = SetLimits | AddDecoration


@_model
class View(Model):
    """The figure as a story places it, with actions applied over it."""

    id: Id
    actions: tuple[Action, ...] = required_list()


@_model
class FigurePackage(Model):
    """A package's document, `spec.json`: its datasets, the parameters its
    figure uses, the figure and its views (at least one)."""

    KIND = "figurePackage"
    figure: Figure
    views: Annotated[tuple[View, ...], NON_EMPTY]
    datasets: tuple[Dataset, ...] = required_list()
    parameters: tuple[Parameter, ...] = required_list()


__all__ = [
    "Action", "AddDecoration", "Arrow", "Artist", "Auto", "Axis", "CATEGORY_COLORMAPS", "COLORMAPS", "CellStyle",
    "ColumnFormat", "ContinuousAxis", "Control", "Dataset", "Decoration", "DiscreteAxis", "DiscreteParameter",
    "Dropdown", "Figure", "FigurePackage", "Fill", "FloatParameter", "Form", "Frame", "GeoJsonLayer", "HeldDataset",
    "Image",
    "IntegerParameter", "Line", "MARKERS", "Map", "MapLayer", "MapLimits", "MapPoints", "Millimetres", "NumberRange", "Option",
    "Panel", "Parameter", "Percent", "Range", "Rect", "ReferencedDataset", "Scatter", "SetLimits", "Share", "Size",
    "Slider", "Stem", "Table", "TimeAxis", "TimeRange", "TimeSeries", "View", "VisibleWhen", "XSpan", "YSpan",
]
