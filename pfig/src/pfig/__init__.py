"""pfig: the `.pfig` figure-package format (doc/pfig-format.md).

A figure package is one figure, compiled, with the data it holds: a zip
(`.pfig`) or a folder (`.pfigf`) holding `spec.json`, `preview.png` and
the seriessource recordings it draws. This package is the format and
nothing else: the model (frozen dataclasses), the codec (`loads`, `dumps`),
the checks against data (`check`) and package reading and writing (`open`,
`write`). It draws nothing, and needs only seriessource.

    import pfig

    with pfig.open("scatter.pfig") as opened:          # checks the package and its held data
        pfig.check(opened.package, {**opened.held, **shared})   # and its referenced data
        pfig.write("copy.pfig", opened.package, {**opened.held, **shared}, preview_png=opened.preview_png)
"""

from .check import MAX_ARTIST_ROWS, MAX_IMAGE_CELLS, check
from .codec import FORMAT_VERSION, dumps, loads
from .errors import DataError, Error, FormatError, PackageError
from .model import (
    CATEGORY_COLORMAPS,
    COLORMAPS,
    MARKERS,
    Action,
    AddDecoration,
    Arrow,
    Artist,
    Auto,
    Axis,
    CellStyle,
    ColumnFormat,
    ContinuousAxis,
    Control,
    Dataset,
    Decoration,
    DiscreteAxis,
    DiscreteParameter,
    Dropdown,
    Figure,
    FigurePackage,
    Fill,
    FloatParameter,
    Form,
    Frame,
    HeldDataset,
    Image,
    IntegerParameter,
    Line,
    GeoJsonLayer,
    Map,
    MapLayer,
    MapLimits,
    MapPoints,
    Millimetres,
    NumberRange,
    Option,
    Panel,
    Parameter,
    Percent,
    Range,
    Rect,
    ReferencedDataset,
    Scatter,
    SetLimits,
    Share,
    Size,
    Slider,
    Stem,
    Table,
    TimeAxis,
    TimeRange,
    TimeSeries,
    View,
    VisibleWhen,
    XSpan,
    YSpan,
)
from .rules import validate
from .package import FOLDER_SUFFIX, ZIP_SUFFIX, OpenedPackage, dataset_path, open, package_kind, write

__all__ = [
    "CATEGORY_COLORMAPS", "COLORMAPS", "FOLDER_SUFFIX", "FORMAT_VERSION", "MARKERS", "MAX_ARTIST_ROWS",
    "MAX_IMAGE_CELLS", "ZIP_SUFFIX",
    "Action", "AddDecoration", "Arrow", "Artist", "Auto", "Axis", "CellStyle", "ColumnFormat", "ContinuousAxis",
    "Control", "Dataset", "Decoration", "DiscreteAxis", "DiscreteParameter", "Dropdown", "Figure", "FigurePackage",
    "Fill", "FloatParameter", "Form", "Frame", "HeldDataset", "Image", "IntegerParameter", "Line", "Map",
    "GeoJsonLayer", "MapLayer", "MapLimits", "MapPoints", "Millimetres", "NumberRange", "Option", "Panel", "Parameter", "Percent", "Range",
    "Rect", "ReferencedDataset", "Scatter", "SetLimits", "Share", "Size", "Slider", "Stem", "Table", "TimeAxis",
    "TimeRange", "TimeSeries", "View", "VisibleWhen", "XSpan", "YSpan",
    "DataError", "Error", "FormatError", "PackageError", "OpenedPackage",
    "check", "dataset_path", "dumps", "loads", "open", "package_kind", "validate", "write",
]
