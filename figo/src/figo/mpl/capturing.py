"""Write normal matplotlib code; get a figure package too.

    import figo.mpl

    fig, (ax1, ax2) = figo.mpl.subplots(2, 1, sharex=True)
    ax1.plot(t, voltage, "b-", label="V")
    ax2.scatter(t, current, s=8)
    fig.savefig("preview.png")                    # an ordinary matplotlib figure
    fig.configure(id="vi", title="V and I").write_figo("vi.figo")

`CapturingAxes` stands in for a matplotlib `Axes`. The calls a build script
mostly uses - `plot`, `scatter`, `fill_between` (as the fill of a line
`plot` drew), `axvspan`/`axhspan`, `axvline`/`axhline`, the limit, label,
title and scale setters - each do two things from one call: draw on the
real `Axes`, and record the equivalent artist or decoration, figo's model
(`figo.Line`, `figo.Scatter`, `figo.XSpan`, ...), so `fig.to_figure()` (and
`fig.write_figo(path)`) builds the figure from the same calls. They take matplotlib's own call shapes:
positional format strings (`plot(x, y, "r--")`), `plot(y)`, several lines
in one `plot` call, keyword aliases (`lw=`, `c=`, `ec=`, ...), `set_xlim((0,
1))` and `set_xlim(left=0)`.

The preview is always what matplotlib itself would draw. Whatever a call
asks for that the figure package cannot hold - a keyword with no
figo field (`zorder=`, `hatch=`), a value outside what a package can
hold (marker `"."`, a symlog scale), a call it has no equivalent for
(`fill_between` with a varying lower bound) - still reaches the preview,
and raises a `CaptureWarning` saying what the figure drawn from the package will
show differently. Nothing changes the figure silently. Turn the warnings
into errors (`warnings.simplefilter("error", CaptureWarning)`) to insist
on an exact match.

Images: `imshow` and `pcolormesh` record a `figo.Image`, the array
written with `RecordingWriter.image` into a recording of the figure's, as a
large series is; `ax.image(dataset, "name")` draws a recording's image. An
`imshow`'s extent and origin become the image's coordinates (origin
"upper", matplotlib's default, puts row 0 at the top: the y axis is
`inverted`); a `pcolormesh`'s 1-D (or separable 2-D) edges or centres are
stored as its coordinates. `fig.colorbar(im)` gives the artist its colour
bar and label. A colormap outside `figo.COLORMAPS` is refused. RGB(A)
arrays, non-separable meshes and the other 2-D calls (`contour`,
`contourf`, `matshow`, `specgram`, `hist2d`, `hexbin`, `pcolor`, ...) draw
in the preview only, with a `CaptureWarning`.

Every other Axes method (`text`, `annotate`, `bar`, `tick_params`, ...)
passes straight through to the real Axes: it draws in the preview and is
not recorded at all.

Large series - millions of points, which neither matplotlib nor a CSV
handles well - go through lightspeed instead: drawn as its zoomable min/max
envelope in the preview, through the same code that draws the package, and recorded as
a `figo.TimeSeries` over a dataset (a seriessource recording). Three ways
in, one result:

    ax.series(dataset, "voltage")    # a dataset the script made or read
    ax.plot(t, v)                    # LARGE_SERIES_POINTS or more: written with RecordingWriter for you
    lightspeed.mpl.plot_series(ax, spec, "v")   # an unmodified lightspeed script (the hook)

A line, scatter or stem holds at most `MAX_ARTIST_ROWS` (1,000,000) points;
more raises - plot it as a large series.

Arrays passed to `plot`/`scatter` become columns of a `CapturingDataset`
shared by every panel of one figure, named from `name=` or auto-numbered,
deduplicated by array identity - the same array reused across panels (a
shared x-axis, say) becomes one column, not a copy per panel.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as _datetime
import functools
import itertools
import math
import sys
import warnings
from pathlib import Path
from typing import Any, Iterator, Sequence

import matplotlib._pylab_helpers as _pylab_helpers
import matplotlib.collections as _mcollections
import matplotlib.dates as _mdates
import matplotlib.lines as _mlines
import matplotlib.patches as _mpatches
import matplotlib.pyplot as _plt
import numpy as np
from matplotlib import cbook
from matplotlib.axes._base import _process_plot_format
from matplotlib.colors import is_color_like, to_hex, to_rgba

import figo
import lightspeed.mpl
import seriessource as ss

from . import artists as panel_render
from ._values import axis_range, ordered, panel_axes_id, plain
from .build import FigureParts, ParameterMatch, ViewBuilder, lowered, unique_views
from .data import MAX_ARTIST_ROWS, Dataset, as_dataset, column_of, csv_dataset, scratch_path
from .drawing import Preview

# A plot() of at least this many points is drawn as a large series - written
# to HDF5 and drawn as lightspeed's zoomable min/max envelope, in the preview
# and in what is drawn from the package - rather than as an ordinary line. `plot(..., large=False)`
# keeps one line as a line; `large=True` makes a shorter one a series.
LARGE_SERIES_POINTS = 200_000

# Captured once, at import time, before `capture()` (below) ever has a
# chance to replace `matplotlib.pyplot.subplots` - `subplots()` always calls
# through this name, never the (possibly patched) live module attribute, so
# patching can never make it recurse into itself.
_REAL_SUBPLOTS = _plt.subplots

# 2-D drawing with no image artist to record: drawn in the preview only, with a warning.
_PREVIEW_ONLY_2D = frozenset({
    "contour", "contourf", "tricontour", "tricontourf", "tripcolor", "matshow", "specgram", "hist2d", "hexbin",
    "pcolor", "pcolorfast", "spy", "quiver", "streamplot", "barbs",
})

# matplotlib's interpolation names, as an image artist's: nearest cells, or antialiased.
_IMAGE_INTERPOLATIONS = {"nearest": "nearest", "none": "nearest", "antialiased": "auto", "auto": "auto"}

_MPL_TO_DRAW_STYLE = {
    None: "straight",
    "default": "straight",
    "steps": "stepsPre",
    "steps-pre": "stepsPre",
    "steps-post": "stepsPost",
    "steps-mid": "stepsMid",
}

_MPL_FILL_STEP_TO_DRAW_STYLE = {None: "straight", "pre": "stepsPre", "post": "stepsPost", "mid": "stepsMid"}

_MPL_TO_LINESTYLE = {
    "-": "-",
    "solid": "-",
    "--": "--",
    "dashed": "--",
    "-.": "-.",
    "dashdot": "-.",
    ":": ":",
    "dotted": ":",
    "None": "none",
    "none": "none",
    " ": "none",
    "": "none",
}

_AXIS_SCALES = ("linear", "log")

# What a package can hold (figo-format.md, 8.3): matplotlib's one-character
# markers, and a line's styles ("none" draws its markers alone).
_VALID_MARKERS = figo.MARKERS
_VALID_LINESTYLES = ("-", "--", "-.", ":", "none")

_share_counter = itertools.count()


class _AutomaticGroup(str):
    """A share group capture named itself, from a counter for the whole
    process: named after its figure (`<figure>-share-<n>`) when the figure
    is made, so the same figure is the same bytes however many came first."""

# pyplot's drawing functions `capture()` sends to the current CapturingAxes.
_PYPLOT_ROUTES = {
    "plot": "plot",
    "scatter": "scatter",
    "stem": "stem",
    "fill_between": "fill_between",
    "axvline": "axvline",
    "axhline": "axhline",
    "axvspan": "axvspan",
    "axhspan": "axhspan",
    "xlim": "set_xlim",
    "ylim": "set_ylim",
    "xlabel": "set_xlabel",
    "ylabel": "set_ylabel",
    "title": "set_title",
    "xscale": "set_xscale",
    "yscale": "set_yscale",
    "legend": "legend",
}


class CaptureWarning(UserWarning):
    """The preview draws something the interactive figure will not show."""


def _warn(message: str) -> None:
    # Point the warning at the caller's own line, however deep inside this
    # module it was raised.
    frame = sys._getframe(1)
    level = 2
    while frame is not None and frame.f_code.co_filename in (__file__, contextlib.__file__):
        frame = frame.f_back
        level += 1
    warnings.warn(message, CaptureWarning, stacklevel=level)


class _Uncaptured:
    """The parts of one call the interactive figure cannot show, reported
    as one warning when the call is done."""

    def __init__(self, call: str) -> None:
        self.call = call
        self.items: list[str] = []

    def add(self, item: str) -> None:
        self.items.append(item)

    def keywords(self, kwargs: dict[str, Any]) -> None:
        for key, value in kwargs.items():
            self.items.append(f"{key}={value!r}")

    def report(self) -> None:
        if self.items:
            _warn(f"{self.call}: the figure package will draw differently from the preview - {'; '.join(self.items)}")


def _capturable_color(value: Any) -> str | None:
    """A colour as a package can hold it (seriessource's colour rule:
    `#rrggbb`, `#rrggbbaa` or a CSS name, kept as written; any other colour
    matplotlib reads, such as "C0", as hex), or None when `value` is not one
    colour."""

    if isinstance(value, str) and ss.is_color(value):
        return value
    if not is_color_like(value):
        return None
    return to_hex(value, keep_alpha=to_rgba(value)[3] < 1.0)


def _missing_color(mappable: Any) -> str | None:
    """The colour an image's preview draws missing cells in, unless transparent (the default)."""
    bad = mappable.get_cmap().get_bad()
    return None if bad[3] == 0 else to_hex(bad, keep_alpha=bad[3] < 1.0)


def _capturable_marker(marker: Any, uncaptured: "_Uncaptured") -> str | None:
    """`marker` as a package can hold it - any of matplotlib's one-character
    codes - or None, with a warning, for one it cannot (a `$...$` mathtext
    marker, a Path, a vertex list)."""

    if marker is None or marker in _VALID_MARKERS:
        return marker
    uncaptured.add(f"marker={marker!r} (a package's markers are matplotlib's one-character codes)")
    return None


def _categories(values: Any) -> list[str] | None:
    """The distinct strings `values` holds, in first-appearance order (as
    matplotlib orders a categorical axis), or None if they are not strings."""

    try:
        items = list(values)
    except TypeError:
        return None
    if not items or not all(isinstance(item, str) for item in items):
        return None
    return list(dict.fromkeys(items))


def _axis_categories(axis: Any) -> list[str] | None:
    """A matplotlib axis' categories, in its own order - which includes any
    the script declared with `axis.update_units([...])` and never drew."""

    from matplotlib.category import UnitData

    units = getattr(axis, "units", None)
    if isinstance(units, UnitData) and units._mapping:
        return list(units._mapping)
    return None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _as_sized(values: Any) -> Any:
    return values if hasattr(values, "__len__") else np.asarray(list(values))


def _looks_like_same_data(a: Sequence[Any], b: Sequence[Any]) -> bool:
    """A cheap, sampled equality check - same length, and a handful of
    positions (all of them, for a short array) either exactly equal or
    numerically close. Only meant to catch an accidental duplicate capture
    of the same data under a second name; a false negative (two equal
    arrays this misses) just means no warning, not a wrong result."""

    if len(a) != len(b) or len(a) == 0:
        return False
    # Positional, whatever the container (a pandas Series indexes by label).
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    indices = range(len(a)) if len(a) <= 20 else (0, len(a) // 4, len(a) // 2, (3 * len(a)) // 4, len(a) - 1)
    for i in indices:
        x, y = a[i], b[i]
        if _is_number(x) and _is_number(y):
            if not math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12):
                return False
        elif x != y:
            return False
    return True


def _split_plot_args(args: tuple[Any, ...]) -> list[tuple[Any, Any, str | None]]:
    """`plot`'s positional arguments as matplotlib reads them: repeated
    groups of `[x], y, [fmt]`."""

    groups: list[tuple[Any, Any, str | None]] = []
    rest = list(args)
    while rest:
        if len(rest) >= 2 and isinstance(rest[1], str):
            groups.append((None, rest[0], rest[1]))
            rest = rest[2:]
        elif len(rest) >= 3 and isinstance(rest[2], str):
            groups.append((rest[0], rest[1], rest[2]))
            rest = rest[3:]
        elif len(rest) >= 2:
            groups.append((rest[0], rest[1], None))
            rest = rest[2:]
        else:
            groups.append((None, rest[0], None))
            rest = rest[1:]
    return groups


def _date_numbers(values: Any) -> np.ndarray | None:
    """`values` as matplotlib date numbers (days since 1970-01-01 UTC, the
    coordinates a time axis draws in), or None if they are not
    dates."""

    array = np.asarray(values)
    if array.dtype.kind == "M" or (
        array.dtype.kind == "O" and array.size and isinstance(array.flat[0], (_datetime.date, np.datetime64))
    ):
        return np.asarray(_mdates.date2num(array), dtype=float)
    return None


# What dates plotted on x make the axis: whole days a calendar-day axis,
# whole months (numpy's datetime64[M]) a monthly one, instants a UTC one.
# The calendar of a time axis drawn with dates of each kind (`_date_kind`), as the format's.
_CALENDARS = {"day": "day", "month": "month", "instant": None}


def _date_kind(values: Any) -> str | None:
    """"day", "month" or "instant" for dates, by what they resolve; None for anything else."""

    array = np.asarray(values)
    if array.dtype.kind == "M":
        unit = np.datetime_data(array.dtype)[0]
        return "month" if unit in ("Y", "M") else "day" if unit in ("W", "D") else "instant"
    if array.dtype.kind == "O" and array.size and isinstance(array.flat[0], (_datetime.date, np.datetime64)):
        present = [value for value in array.flat if value is not None]
        if all(isinstance(value, _datetime.date) and not isinstance(value, _datetime.datetime) for value in present):
            return "day"
        return "instant"
    return None


def _date_column(values: Any, kind: str) -> np.ndarray:
    """Dates of `kind` as the column a dataset holds them in: days as
    `datetime64[D]` (a `date` column), instants as `datetime64[ns]` (a
    `datetime` column), both placed in days since 1970 as lightspeed places
    them; months as `datetime64[M]` (a `calendarPeriod` column, "2024-01"),
    which a monthly calendar axis draws evenly spaced."""

    if kind == "month":
        return np.asarray(values).astype("datetime64[M]")
    if kind == "day":
        array = np.asarray(values)
        if array.dtype.kind == "M":
            return array.astype("datetime64[D]")
        return np.array([np.datetime64("NaT") if value is None else value for value in array.flat], dtype="datetime64[D]")
    return _date_ns(values).view("datetime64[ns]")


def _date_ns(values: Any) -> np.ndarray | None:
    """`values` as integer nanoseconds since 1970-01-01 UTC, or None if they
    are not dates: exact for numpy datetimes, to the microsecond or so for
    Python ones (which go through matplotlib's date numbers)."""

    array = np.asarray(values)
    if array.dtype.kind == "M":
        return array.astype("datetime64[ns]").astype(np.int64)
    numbers = _date_numbers(array)
    return None if numbers is None else np.round(numbers * panel_render.NS_PER_DAY).astype(np.int64)


def _date_number(value: Any) -> float | None:
    if isinstance(value, (_datetime.date, np.datetime64)):
        return float(_mdates.date2num(value))
    return None


def _utc_text(date_number: float) -> str:
    return _mdates.num2date(date_number).isoformat()


@dataclasses.dataclass
class _XWindow:
    """An x-axis limit, or an x span or line, written once `to_panel` knows
    whether the axis is a time axis."""

    kind: str  # "limits" or "window"
    lower: float
    upper: float
    style: dict[str, Any]


def _series_dates(spec: ss.RecordingSpec, column: str) -> str | None:
    """The kind of dates a column's table places its rows at (`_date_kind`'s
    "instant" or "day"), from its axis kind (`ss.axis_kind`); None for numbers."""
    return {"utc": "instant", "dates": "day"}.get(ss.axis_kind(spec.table_of(column)))


def _only_column(spec: ss.RecordingSpec) -> str:
    """The column `plot_series(ax, spec)` draws when given none: the one that is not an x column."""
    names = [column.name for table in spec.tables for column in table.columns if column.name != table.x]
    if len(names) != 1:
        raise ValueError(f"recording {spec.id!r} has {len(names)} columns: name the one to plot")
    return names[0]


def _too_many(call: str, count: int) -> None:
    """A line, scatter or stem holds at most MAX_ARTIST_ROWS points, as a reader reads them."""
    if count > MAX_ARTIST_ROWS:
        raise ValueError(
            f"{call}: {count:,} points is more than a {call} can hold ({MAX_ARTIST_ROWS:,}); "
            "plot it as a large series (plot(..., large=True), or ax.series(dataset, column))"
        )


def _recorded(mpl_name: str) -> Any:
    """A recording method that, once its panel's figure has been built
    (`to_figure`, which `write_figo` and a report's `add_figure` call), only
    draws on the preview (as `Axes.<mpl_name>`) and warns: the figure was
    built from what was recorded by then."""

    def wrap(method: Any) -> Any:
        @functools.wraps(method)
        def inner(self: "CapturingAxes", *args: Any, **kwargs: Any) -> Any:
            if self._added_as is None:
                return method(self, *args, **kwargs)
            for key in ("name", "x_name", "fill_color", "fill_alpha", "fill_baseline"):
                kwargs.pop(key, None)
            _warn(
                f"{mpl_name}: figure {self._added_as!r} was already built (to_figure, write_figo), so this draws "
                "in the preview only - make every call before"
            )
            return getattr(self.mpl_axes, mpl_name)(*args, **kwargs)

        return inner

    return wrap


def _visible_when(method: Any) -> Any:
    """Lets a drawing method take `visible_when=`: the artists the call
    records are shown only while a control parameter has a value
    (`parameter.when(value)`). The preview shows what the figure first
    shows: a call whose match is not the parameter's starting value draws
    hidden, and out of the legend."""

    @functools.wraps(method)
    def inner(self: "CapturingAxes", *args: Any, visible_when: Any = None, **kwargs: Any) -> Any:
        if visible_when is None:
            return method(self, *args, **kwargs)
        if not isinstance(visible_when, ParameterMatch):
            raise TypeError(
                f"visible_when= takes a match - parameter.when(value) for a ControlParameter - not {visible_when!r}"
            )
        before = len(self._recorded)
        children = {id(child) for child in self.mpl_axes.get_children()}
        result = method(self, *args, **kwargs)
        shown_when = visible_when.build()
        for recorded in self._recorded[before:]:
            recorded.artist = dataclasses.replace(recorded.artist, visible_when=shown_when)
        parameter = visible_when.parameter
        known = self.control_parameters.get(parameter.id)
        if known is not None and known.build() != parameter.build():
            raise ValueError(f"two different control parameters are both called {parameter.id!r}")
        self.control_parameters[parameter.id] = parameter
        if visible_when.value != parameter.data_type.effective_default:
            for child in self.mpl_axes.get_children():
                if id(child) not in children:
                    _hide(child)
        return result

    return inner


def _hide(artist: Any) -> None:
    """Hides a preview artist, and keeps it out of the legend."""
    artist.set_visible(False)
    label = artist.get_label()
    if label and not str(label).startswith("_"):
        artist.set_label(f"_hidden {label}")


class CapturingDataset:
    """The dataset backing one or more `CapturingFigure`s: one registry of
    `{column_name: values}`.

    Pass the same `CapturingDataset` to `subplots()` for two figures that
    should share their data (instead of each capturing its own copy): every
    panel of a figure built this way already shares one (so the same array
    plotted on two panels - a shared x-axis, say - becomes one column, not
    a copy per panel), and two figures sharing the same `CapturingDataset`
    additionally dedupe *across* figures - a figure that re-plots the exact
    same array object another figure already captured just gets back that
    same column name, no `name=` needed, and `dataset_id` (see below) only
    needs setting once for both to end up pointing at the one dataset a
    report holds.

    A package's CSV dataset holds columns of one length, so columns of
    another length than the first one captured go into a dataset of their
    own when the figure is added (see `partition`).

    `register()` is what `CapturingAxes.scatter()`/`.plot()` call to get a
    column name for an array, deduplicated by identity. `name_for()` is the
    reverse lookup - "what did you call this array" - for anything that
    still needs the name explicitly (building a `Panel` by hand, say).
    """

    def __init__(self, *, build_dir: str | Path | None = None) -> None:
        self.columns: dict[str, Any] = {}
        # Where the files of large series held only in memory are written
        # until the package is: `build_dir`, or the scratch folder (figo.mpl.data).
        self._build_dir = Path(build_dir) if build_dir is not None else None
        # Large series: datasets the script made (or lightspeed's hook was
        # given), by id, and ones written here, by key - their ids are
        # `<dataset_id>-<key>`, settled when a figure is added.
        self._declared: dict[str, Dataset] = {}
        self._written: dict[str, Dataset] = {}
        self._series_counter = itertools.count()
        # The id this dataset is written under, set by the first figure's
        # `to_figure()` (a report's `add_figure`) that uses it;
        # every other figure sharing it then defaults to that same id
        # instead of each computing (and registering) its own.
        self.dataset_id: str | None = None
        self._by_identity: dict[int, str] = {}
        self._counter = itertools.count()
        self._indices: dict[int, np.ndarray] = {}
        # Dates captured as a dataset holds them, by the identity of the array
        # the script passed; the original is kept so its id stays its own.
        self._as_dates: dict[int, tuple[Any, Any, str]] = {}
        # Datasets read from a file (`read_dataset`) whose columns artists
        # are bound to, by id, with the columns used: none of their data is
        # captured here, and whatever adds the figure must have them.
        self.shared: dict[str, Dataset] = {}
        self.package_columns: dict[str, set[str]] = {}
        # The CSV datasets made of the columns (`csv_datasets`), by group, columns and provenance.
        self._csv_made: dict[tuple[str, tuple[str, ...], int], Dataset] = {}

    def package_column(self, values: Any) -> tuple[Any, str] | None:
        """The dataset and column `values` is, if a dataset read from a file handed it out."""
        if values is None:
            return None
        found = column_of(values)
        if found is None or found[0].path is None:
            return None
        package, _ = found
        known = self.shared.get(package.id)
        if known is not None and known is not package and known.data_sha256 != package.data_sha256:
            raise ValueError(
                f"this figure plots from two different datasets both called {package.id!r} "
                f"({known.path} and {package.path})"
            )
        return found

    def use_package_column(self, package: Any, column: str) -> None:
        self.shared.setdefault(package.id, package)
        self.package_columns.setdefault(package.id, set()).add(column)

    def register(self, values: Sequence[Any], *, name: str | None = None) -> str:
        key = id(values)
        cached = self._by_identity.get(key)
        if cached is not None:
            return cached
        self._warn_if_package_data(values, name)
        self._warn_if_similar_to_existing(values, name)
        column = name or f"col{next(self._counter)}"
        while column in self.columns:
            column = f"{column}_{next(self._counter)}"
        self.columns[column] = values
        self._by_identity[key] = column
        return column

    def register_dates(self, values: Any, *, name: str | None = None) -> tuple[str, str] | None:
        """Registers `values`, if they are dates, as a dataset holds them
        (`_date_column`), and returns the column and the kind of date (None
        if not dates). The same array object always comes back as the same
        column."""

        cached = self._as_dates.get(id(values))
        if cached is not None:
            return self.register(cached[1], name=name), cached[2]
        kind = _date_kind(values)
        if kind is None:
            return None
        column = _date_column(values, kind)
        self._as_dates[id(values)] = (values, column, kind)
        return self.register(column, name=name), kind

    def series_key(self, name: str | None) -> str:
        key = name or f"series{next(self._series_counter)}"
        while key in self._written:
            key = f"{key}_{next(self._series_counter)}"
        return key

    def build_path(self, key: str) -> Path:
        if self._build_dir is None:
            return scratch_path(key, ".h5")
        self._build_dir.mkdir(parents=True, exist_ok=True)
        path = self._build_dir / f"{key}.h5"
        counter = itertools.count(1)
        while path.exists():
            path = self._build_dir / f"{key}-{next(counter)}.h5"
        return path

    def add_written(self, key: str, dataset: Dataset) -> None:
        self._written[key] = dataset

    def add_declared(self, dataset: Dataset) -> None:
        existing = self._declared.get(dataset.id)
        if existing is not None and existing is not dataset and existing.data_sha256 != dataset.data_sha256:
            raise ValueError(f"two different datasets are both called {dataset.id!r}")
        self._declared.setdefault(dataset.id, dataset)

    def series_dataset_id(self, ref: tuple[str, str], dataset_id: str) -> str:
        kind, name = ref
        return name if kind in ("declared", "shared") else f"{dataset_id}-{name}"

    def series_datasets(self, dataset_id: str) -> list[Dataset]:
        """Every dataset this dataset's figures draw as a large series and a
        package holds: those the script made, and those
        written here, with their final ids (`<dataset_id>-<key>`)."""
        written = [Dataset(dataclasses.replace(dataset.spec, id=f"{dataset_id}-{key}")) for key, dataset in self._written.items()]
        return [*self._declared.values(), *written]

    def csv_datasets(self, dataset_id: str, *, provenance: Any = None) -> list[Dataset]:
        """The datasets of the columns captured so far, one CSV dataset of
        each length (`partition`), made once for each set of columns. A
        later figure sharing this dataset may have captured more: its copy,
        with those too, replaces the earlier one in a report
        (`Dataset.origin` is this)."""
        made = []
        for group_id, columns in self.partition(dataset_id).items():
            key = (group_id, tuple(columns), id(provenance))
            dataset = self._csv_made.get(key)
            if dataset is None:
                dataset = csv_dataset(id=group_id, columns=columns, provenance=provenance)
                dataset.origin = self
                self._csv_made[key] = dataset
            made.append(dataset)
        return made

    def index_for(self, length: int) -> np.ndarray:
        """The implicit x of `plot(y)` - 0, 1, 2, ... - one array per length,
        so every `plot(y)` of that length shares one column."""

        index = self._indices.get(length)
        if index is None:
            index = np.arange(length, dtype=float)
            self._indices[length] = index
            self.register(index, name="index")
        return index

    def name_for(self, values: Sequence[Any]) -> str:
        """The column name `values` was registered under - found by the same
        identity `register()` dedupes on, not by guessing a string. Lets
        another figure bind to this dataset (via its `dataset_id`) instead
        of capturing a duplicate copy of the same array."""

        try:
            return self._by_identity[id(values)]
        except KeyError:
            raise ValueError(
                "this dataset never captured that array - pass the exact object scatter()/plot() was given"
            ) from None

    def partition(self, dataset_id: str) -> dict[str, dict[str, Any]]:
        """The columns grouped into the package datasets they go into:
        `dataset_id` for the first length captured, `<dataset_id>-n<length>`
        for each other length. Stable as columns are added, since the first
        length never changes."""

        groups: dict[str, dict[str, Any]] = {}
        for column, values in self.columns.items():
            groups.setdefault(self.dataset_of(column, dataset_id), {})[column] = values
        return groups

    def dataset_of(self, column: str, dataset_id: str) -> str:
        length = len(self.columns[column])
        first_length = len(next(iter(self.columns.values())))
        return dataset_id if length == first_length else f"{dataset_id}-n{length}"

    def _warn_if_package_data(self, values: Any, name: str | None) -> None:
        found = column_of(values)
        if found is not None and found[0].path is not None:
            package, column = found
            _warn(
                f"column {column!r} of dataset {package.id!r} is copied into this figure: an artist refers "
                "to a dataset only when all its columns come from one table of it, and only from plot, "
                "scatter and stem"
            )
            return
        base = getattr(values, "base", None)
        found = column_of(base) if base is not None else None
        if found is not None and found[0].path is not None:
            package, column = found
            _warn(
                f"column {name or '<auto>'!r} is a slice of column {column!r} of dataset {package.id!r}, "
                "so it is copied into this figure; to show part of a column, plot all of it and narrow the "
                "view with set_xlim or fig.view().xlim(...)"
            )

    def _warn_if_similar_to_existing(self, values: Sequence[Any], name: str | None) -> None:
        for existing_name, existing_values in self.columns.items():
            if existing_values is values:
                continue
            if _looks_like_same_data(values, existing_values):
                _warn(
                    f"column {name or '<auto>'!r} looks like a duplicate of already-registered column "
                    f"{existing_name!r} - same length, same (or near-identical) values. If this is "
                    f"the same data, pass the same array object so it dedupes instead of being copied."
                )
                return


@dataclasses.dataclass
class _Binding:
    """An artist's columns in a dataset read from a file (CapturingAxes._bind)."""

    data: str
    y: str
    x: str | None
    extras: list[str | None]


class _PreviewIndex(np.ndarray):
    """0, 1, 2, ...: the x a dataset's column is drawn against in the preview
    when its table has no x it can draw (`_package_x`); the artist itself
    plots against the table's x."""

    def __new__(cls, values: np.ndarray) -> "_PreviewIndex":
        return np.asarray(values).view(cls)


@dataclasses.dataclass
class _Recorded:
    """One artist a panel recorded, figo's model: its `data` is None until
    `to_panel` binds it to the dataset its columns went into, or `ref` says
    where its recording's id comes from (`CapturingDataset.series_dataset_id`,
    for a large series or an image). `preview` is its preview artist, where
    the script may have given it a colour bar."""

    artist: Any
    ref: tuple[str, str] | None = None
    preview: Any = None


@dataclasses.dataclass
class _Plotted:
    """One `plot()` line, kept so a later `fill_between` can find it."""

    x: Any
    y: Any
    recorded: _Recorded
    mpl_line: Any


@dataclasses.dataclass(frozen=True)
class _YLimits:
    """The y limits `set_ylim` left the axes with."""

    range: figo.NumberRange


class CapturingAxes:
    def __init__(
        self,
        mpl_axes: Any,
        *,
        dataset: "CapturingDataset | None" = None,
        share_x: str | None = None,
    ) -> None:
        self.mpl_axes = mpl_axes
        # Shared with every other panel of the same CapturingFigure when
        # `subplots()` built this one; standalone construction gets its own,
        # so column registration still works, just with nothing to share.
        self.dataset = dataset if dataset is not None else CapturingDataset()
        # Every artist recorded, in the order drawn: the panel draws them in this order.
        self._recorded: list[_Recorded] = []
        # Its limits and decorations, in the order set: an `_XWindow` (an x
        # limit or decoration, written once the x axis's kind is known),
        # `_YLimits`, or a decoration (figo's model).
        self.actions: list[Any] = []
        self.title: str | None = None
        self.x_label: str | None = None
        self.y_label: str | None = None
        self.y_scale: str = "linear"
        self.x_scale: str = "linear"
        # The panel's x share group in the real figure: panels with the same
        # one pan/zoom together, as matplotlib's sharex links them. Never
        # left unset - a panel with no share group joins every
        # other such panel, which is not what an unshared matplotlib Axes
        # does.
        self.share_x = share_x if share_x is not None else _AutomaticGroup(f"panel-{next(_share_counter)}")
        # The panel's y share group, as matplotlib's sharey links them;
        # unset, its y-axis is its own (as a figo y-axis is by default).
        self.share_y: str | None = None
        # An explicit Panel id, for panel_ids/to_panel; left unset, both
        # fall back to the figure's default <figure id>-plot<n> naming.
        self.panel_id: str | None = None
        # This panel's height relative to the others in a stacked figure
        # (`subplots(height_ratios=...)` sets it); unset is 1.
        self.height: float | None = None
        # The panel's exact place in the figure, (left, bottom, width,
        # height) as figure fractions, for a grid that is not one column -
        # `to_figure()` sets it from where matplotlib put it.
        self.frame: tuple[float, float, float, float] | None = None
        self._plotted: list[_Plotted] = []
        # True once dates are drawn on x: the panel's x-axis is a time axis,
        # of the kind of the dates drawn (`_date_kind`; None until data is).
        self.x_time = False
        self.x_date_kind: str | None = None
        # The categories strings drawn on an axis have made it a discrete one,
        # in matplotlib's first-appearance order; None while it is numeric.
        self.x_categories: list[str] | None = None
        self.y_categories: list[str] | None = None
        # The id of the figure this panel was built into (`to_figure`); after
        # that, its calls only draw on the preview.
        self._added_as: str | None = None
        # The control parameters this panel's `visible_when=` matches name,
        # by id: adding the figure adds them, and its package carries them.
        self.control_parameters: dict[str, Any] = {}

    def recorded_artists(self, kind: type | None = None) -> list[Any]:
        """The artists recorded so far, figo's model, in the order drawn;
        of one kind (`figo.Scatter`, say) when given."""
        return [recorded.artist for recorded in self._recorded if kind is None or isinstance(recorded.artist, kind)]

    @property
    def columns(self) -> dict[str, Any]:
        return self.dataset.columns

    def _register(self, values: Sequence[Any], *, name: str | None) -> str:
        return self.dataset.register(values, name=name)

    def _bind(
        self, kind: str, y: Any, x: Any, extras: Sequence[Any], *, name: str | None, x_name: str | None
    ) -> "_Binding | None":
        """How an artist refers to a dataset's columns, or None to capture its data as usual.

        It refers to a dataset read from a file (`read_dataset`) when all its
        columns (y, x, and a scatter's colour and size) are of one table of
        that dataset. Anything else mixed is captured - copied - instead.
        """
        y_found = self.dataset.package_column(y)
        x_found = self.dataset.package_column(x)
        extra_found = [self.dataset.package_column(value) if value is not None else None for value in extras]
        if y_found is None and x_found is None and not any(extra_found):
            return None
        if name is not None or x_name is not None:
            raise ValueError(
                f"{kind}: name=/x_name= name columns this figure captures; a dataset's column "
                "already has its name"
            )
        if y_found is None:
            return None
        package, y_column = y_found
        if x is not None and x_found is None:
            return None  # an x the script made: the artist's columns are captured
        found = [y_found, *([x_found] if x_found is not None else []), *(f for f in extra_found if f is not None)]
        if any(value is not None and f is None for value, f in zip(extras, extra_found)):
            return None
        if any(f[0] is not package for f in found):
            return None
        table = package.spec.table_of(y_column)
        if any(package.spec.table_of(f[1]).name != table.name for f in found):
            return None
        rows = table.row_count or 0
        _too_many(kind, rows)
        for _, column in found:
            self.dataset.use_package_column(package, column)
        x_column = x_found[1] if x_found is not None else None
        if x_found is not None and package.dtype(x_column) in ("date", "datetime"):
            # Days make a calendar-day axis, instants a UTC one.
            self._note_x_dates("day" if package.dtype(x_column) == "date" else "instant")
        return _Binding(
            data=package.id,
            y=y_column,
            x=x_column,
            extras=[f[1] if f is not None else None for f in extra_found],
        )

    def _package_x(self, y: Any) -> Any:
        """The x a dataset's column is drawn against when the script gives
        none: its table's x column, or (a table without one, or of periods)
        0, 1, 2, ... for the preview only, the artist drawing against the
        table's x."""
        found = self.dataset.package_column(y)
        if found is None:
            return None
        package, column = found
        table = package.spec.table_of(column)
        if table.x is not None and table.x_column.dtype != "calendarPeriod":
            return package[table.x]
        return _PreviewIndex(np.arange(len(y), dtype=float))

    def _note_categories(self, x: Any, y: Any) -> None:
        for axis, values in (("x", x), ("y", y)):
            found = _categories(values)
            if found is None:
                continue
            current = getattr(self, f"{axis}_categories") or []
            setattr(self, f"{axis}_categories", list(dict.fromkeys([*current, *found])))

    def _register_x(self, values: Sequence[Any], *, name: str | None) -> str:
        registered = self.dataset.register_dates(values, name=name)
        if registered is not None:
            column, kind = registered
            self._note_x_dates(kind)
            return column
        return self._register(values, name=name)

    def _note_x_dates(self, kind: str) -> None:
        """Dates of `kind` are drawn on x: one panel's x-axis is one kind of time axis."""
        if self.x_date_kind is not None and self.x_date_kind != kind:
            words = {"day": "whole days", "month": "whole months (datetime64[M])", "instant": "instants (datetimes)"}
            raise ValueError(
                f"this panel's x already holds {words[self.x_date_kind]}, so it cannot also draw {words[kind]}: "
                "convert one to the other (e.g. dates.astype('datetime64[D]'))"
            )
        self.x_time = True
        self.x_date_kind = kind

    def _x_number(self, value: Any) -> Any:
        """An x position as the axis holds it: a date becomes a date number
        (and makes this a time axis)."""

        number = _date_number(value)
        if number is None:
            return value
        self.x_time = True
        return number

    # -- plot ---------------------------------------------------------------

    @_visible_when
    @_recorded("plot")
    def plot(
        self,
        *args: Any,
        name: str | None = None,
        x_name: str | None = None,
        fill_color: str | None = None,
        fill_alpha: float | None = None,
        fill_baseline: float = 0.0,
        large: bool | None = None,
        **kwargs: Any,
    ) -> list[Any]:
        """`Axes.plot`, recording each line as a `figo.Line`.

        `name=`/`x_name=` name the y and x columns (auto-numbered when
        unset); `fill_color`/`fill_alpha`/`fill_baseline` fill the line
        down to a baseline, as a line's `fill` can (or call `fill_between`
        straight after). Returns the list of lines, as matplotlib does.
        """

        if kwargs.get("data") is not None:
            uncaptured = _Uncaptured("plot")
            uncaptured.add("data=")
            uncaptured.report()
            return self.mpl_axes.plot(*args, **kwargs)
        kwargs.pop("data", None)
        kwargs = cbook.normalize_kwargs(kwargs, _mlines.Line2D)
        groups: list[tuple[Any, Any, str | None]] = []
        for x, y, fmt in _split_plot_args(args):
            y = _as_sized(y)
            if np.ndim(y) == 2:
                # A 2-D y is one line per column, as matplotlib draws it.
                y_array = np.asarray(y)
                groups.extend((x, y_array[:, column], fmt) for column in range(y_array.shape[1]))
            else:
                groups.append((x, y, fmt))
        lines = []
        for index, (x, y, fmt) in enumerate(groups):
            group_name = name if name is None or len(groups) == 1 else f"{name}_{index}"
            group_x_name = x_name if x_name is None or len(groups) == 1 else f"{x_name}_{index}"
            lines.append(
                self._plot_one(
                    x,
                    y,
                    fmt,
                    dict(kwargs),
                    name=group_name,
                    x_name=group_x_name,
                    fill_color=fill_color,
                    fill_alpha=fill_alpha,
                    fill_baseline=fill_baseline,
                    large=large,
                )
            )
        return lines

    def _plot_one(
        self,
        x: Any,
        y: Any,
        fmt: str | None,
        kwargs: dict[str, Any],
        *,
        name: str | None,
        x_name: str | None,
        fill_color: str | None,
        fill_alpha: float | None,
        fill_baseline: float,
        large: bool | None = None,
    ) -> Any:
        # A dataset's column is drawn from the dataset's own data, never
        # written out again as a large series.
        from_package = self.dataset.package_column(y) is not None
        # Months are drawn evenly spaced on a monthly axis, where lightspeed places days.
        months = x is not None and _date_kind(x) == "month"
        if large and from_package:
            raise ValueError("plot(large=True): a dataset's column is drawn from the dataset, not written again "
                             "as a large series; draw it with ax.series(dataset, column)")
        if large and months:
            raise ValueError("plot(large=True): whole months are drawn evenly spaced on a monthly axis, which a "
                             "large series is not; give the dates as days (dates.astype('datetime64[D]'))")
        if not from_package and not months and (large or (large is None and len(y) >= LARGE_SERIES_POINTS)):
            line = self._plot_large(
                x, y, fmt, kwargs, name=name, explicit=bool(large), fill=fill_color is not None or fill_alpha is not None
            )
            if line is not None:
                return line
        uncaptured = _Uncaptured("plot")
        if x is None and from_package:
            x = self._package_x(y)
        if x is None:
            x = self.dataset.index_for(len(y))
        x = _as_sized(x)
        _too_many("line", len(y))
        if np.ndim(x) != 1 or _date_numbers(y) is not None:
            uncaptured.add("a 2-D x" if np.ndim(x) != 1 else "dates on the y-axis")
            uncaptured.report()
            return self.mpl_axes.plot(x, y, *([fmt] if fmt else []), **kwargs)[0]

        fmt_linestyle, fmt_marker, fmt_color = _process_plot_format(fmt) if fmt else (None, None, None)
        label = kwargs.pop("label", None)
        color = kwargs.pop("color", fmt_color)
        linestyle = kwargs.pop("linestyle", fmt_linestyle)
        marker = kwargs.pop("marker", fmt_marker)
        linewidth = kwargs.pop("linewidth", None)
        alpha = kwargs.pop("alpha", None)
        drawstyle = kwargs.pop("drawstyle", None)
        for key in ("scalex", "scaley"):
            if kwargs.pop(key, True) is not True:
                uncaptured.add(f"{key}=False")

        captured_color = _capturable_color(color) if color is not None else None
        if color is not None and captured_color is None:
            uncaptured.add(f"color={color!r}")
        captured_linestyle = _MPL_TO_LINESTYLE.get(linestyle) if isinstance(linestyle, str) else None
        if linestyle is not None and captured_linestyle not in _VALID_LINESTYLES:
            captured_linestyle = None
            uncaptured.add(f"linestyle={linestyle!r}")
        captured_marker = None if marker in (None, "None", "none", "") else marker
        captured_marker = _capturable_marker(captured_marker, uncaptured)
        if captured_linestyle == "none" and captured_marker is None and marker not in (None, "None", "none", ""):
            # A markers-only line whose marker a package cannot hold would draw
            # nothing at all; plain circles are the nearest thing that draws.
            captured_marker = "o"
        captured_linewidth = linewidth if linewidth is not None and _is_number(linewidth) and linewidth > 0 else None
        if linewidth is not None and captured_linewidth is None:
            uncaptured.add(f"linewidth={linewidth!r}")
        captured_alpha = alpha if alpha is not None and _is_number(alpha) and 0.0 <= alpha <= 1.0 else None
        if alpha is not None and captured_alpha is None:
            uncaptured.add(f"alpha={alpha!r}")
        draw_style = _MPL_TO_DRAW_STYLE.get(drawstyle) if drawstyle is None or isinstance(drawstyle, str) else None
        if draw_style is None:
            uncaptured.add(f"drawstyle={drawstyle!r}")
            kwargs["drawstyle"] = drawstyle
        captured_fill = _capturable_color(fill_color) if fill_color is not None else None
        if fill_color is not None and captured_fill is None:
            uncaptured.add(f"fill_color={fill_color!r}")
        uncaptured.keywords({key: value for key, value in kwargs.items() if key != "drawstyle"})

        # The preview first: if matplotlib rejects the call, nothing is recorded.
        line = panel_render.draw_line(
            self.mpl_axes,
            x,
            y,
            label=label,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            draw_style=draw_style,
            marker=marker,
            alpha=alpha,
            fill_color=fill_color,
            fill_alpha=fill_alpha,
            fill_baseline=fill_baseline,
        )
        if kwargs:
            line.set(**kwargs)

        binding = self._bind("line", y, None if isinstance(x, _PreviewIndex) else x, (), name=name, x_name=x_name)
        if binding is not None:
            y_col, x_col = binding.y, binding.x
        else:
            if isinstance(x, _PreviewIndex):
                x = self.dataset.index_for(len(y))
            x_col = self._register_x(x, name=x_name if x_name is not None else (f"{name}_x" if name is not None else None))
            y_col = self._register(y, name=name)
        recorded = _Recorded(figo.Line(
            data=binding.data if binding is not None else None,
            y=y_col,
            x=x_col or None,
            label=None if label is None else str(label),
            color=captured_color,
            line_style=captured_linestyle,
            line_width=plain(captured_linewidth),
            draw_style=draw_style or "straight",
            marker=captured_marker,
            alpha=plain(captured_alpha),
            fill=None if captured_fill is None else figo.Fill(
                color=captured_fill, alpha=plain(fill_alpha), baseline=plain(fill_baseline)),
        ))
        self._recorded.append(recorded)
        self._note_categories(x, y)
        self._plotted.append(_Plotted(x=x, y=y, recorded=recorded, mpl_line=line))
        uncaptured.report()
        return line

    # -- large series -------------------------------------------------------

    @_visible_when
    def series(
        self,
        dataset: Any,
        column: str,
        *,
        label: str | None = None,
        color: str | None = None,
        fill_color: str | None = None,
        fill_alpha: float | None = None,
        target_buckets: int | None = None,
        show_missing: bool = True,
    ) -> Any:
        """Plots `column` of a dataset (a `Dataset` the script made or read,
        a seriessource `RecordingSpec`, or an `.ssrec` path) as a large
        series: lightspeed's zoomable min/max envelope, drawn in the preview
        through the same code that draws the package, and recorded as a
        `figo.TimeSeries`. The package holds a dataset the script made; one
        read from a file (`read_dataset`) it refers to. Missing rows are marked unless `show_missing=False`.
        Returns the preview's `lightspeed.mpl.SeriesPlot`."""

        dataset = as_dataset(dataset)
        if column not in dataset.columns:
            raise ValueError(f"dataset {dataset.id!r} has no column {column!r}; it has {', '.join(dataset.columns)}")
        style = dict(label=label, color=color, fill_color=fill_color, fill_alpha=fill_alpha, target_buckets=target_buckets)
        zoom = self._draw_series(dataset.spec, column, show_missing=show_missing, **style)
        if self._added_as is not None:
            _warn(f"series: figure {self._added_as!r} was already built (to_figure, write_figo), so this draws in the preview only")
            return zoom
        if dataset.path is not None:
            # Read from a file: referred to, as its columns are.
            known = self.dataset.shared.get(dataset.id)
            if known is not None and known is not dataset and known.data_sha256 != dataset.data_sha256:
                raise ValueError(f"this figure plots from two different datasets both called {dataset.id!r}")
            self.dataset.use_package_column(dataset, column)
            ref = ("shared", dataset.id)
        else:
            self.dataset.add_declared(dataset)
            ref = ("declared", dataset.id)
        style.update(color=_capturable_color(color) if color is not None else None,
                     fill_color=_capturable_color(fill_color) if fill_color is not None else None)
        self._record_series(ref, column, show_missing=show_missing, dates=_series_dates(dataset.spec, column), **style)
        return zoom

    def __lightspeed_plot_series__(
        self,
        spec: Any,
        column: str | None = None,
        *,
        label: str | None = None,
        color: str | None = None,
        fill_color: str | None = None,
        fill_alpha: float | None = None,
        target_buckets: int | None = None,
        show_missing: bool = True,
        **preview_only: Any,
    ) -> Any:
        """`lightspeed.mpl.plot_series(ax, spec, column, ...)` on this panel:
        drawn in the preview as plot_series draws it, and recorded as a large
        series of the recording it was given, which becomes one of the
        figure's datasets (checked, if it was not)."""

        zoom = lightspeed.mpl.plot_series(
            self.mpl_axes, spec, column, label=label, color=color, fill_color=fill_color, fill_alpha=fill_alpha,
            target_buckets=target_buckets, show_missing=show_missing, **preview_only,
        )
        if self._added_as is not None:
            _warn(f"plot_series: figure {self._added_as!r} was already built (to_figure, write_figo), so this draws in the preview only")
            return zoom
        if column is None:
            column = _only_column(spec)
        dataset = as_dataset(spec)
        self.dataset.add_declared(dataset)
        self._record_series(
            ("declared", dataset.id), column, label=label, color=_capturable_color(color) if color is not None else None,
            fill_color=_capturable_color(fill_color) if fill_color is not None else None, fill_alpha=fill_alpha,
            target_buckets=target_buckets, show_missing=show_missing, dates=_series_dates(spec, column),
        )
        return zoom

    def _draw_series(self, spec: ss.RecordingSpec, column: str, *, show_missing: bool, **style: Any) -> Any:
        if _series_dates(spec, column) is not None:
            self.mpl_axes.xaxis_date()
        try:
            return lightspeed.mpl.plot_series(self.mpl_axes, spec, column, show_missing=show_missing, **style)
        except ss.NotDownloaded as error:
            _warn(
                f"series: dataset {spec.id!r} reads a url file not downloaded, so the preview leaves it out; the "
                f"interactive figure draws it once the file is downloaded ({error})"
            )
            return None

    def _record_series(
        self,
        ref: tuple[str, str],
        column: str,
        *,
        label: str | None,
        color: str | None,
        fill_color: str | None,
        fill_alpha: float | None,
        target_buckets: int | None,
        show_missing: bool,
        dates: str | None,
    ) -> None:
        artist = figo.TimeSeries(
            data=None,
            y=column,
            label=None if label is None else str(label),
            target_buckets=target_buckets,
            color=color,
            fill_color=fill_color,
            fill_alpha=plain(fill_alpha),
            missing_marker=None if show_missing else "none",
        )
        self._recorded.append(_Recorded(artist, ref=ref))
        if dates is not None:
            self._note_x_dates(dates)

    def _plot_large(
        self, x: Any, y: Any, fmt: str | None, kwargs: dict[str, Any], *, name: str | None, explicit: bool, fill: bool
    ) -> Any:
        """A `plot()` line drawn as a large series instead, written with
        `RecordingWriter` (15.3): its x a range where every step is exactly
        equal (or none was given), else a stored x column, of dates (`date`),
        instants (`datetime`) or numbers. For points that cannot be one:
        with `large=True` (`explicit`) ValueError, else None (with a
        warning), and the points are drawn as a line."""

        def cannot(reason: str) -> None:
            if explicit:
                raise ValueError(f"plot(large=True): these points cannot be a large series ({reason})")
            _warn(f"plot: these points cannot be a large series ({reason}), so they are drawn as a plain line")

        kind = _date_kind(x) if x is not None else None
        try:
            y_values = np.asarray(y, dtype=float)
            # Dates as whole days or integer nanoseconds, so their spacing is compared exactly.
            dates = _date_column(x, kind) if kind is not None else None
            x_values = (None if x is None else np.asarray(x, dtype=float)) if dates is None else dates.view(np.int64)
        except (TypeError, ValueError):
            y_values = None
        if y_values is None or y_values.ndim != 1 or (x_values is not None and x_values.shape != y_values.shape):
            return cannot("not 1-D numbers")
        if x_values is not None and np.any(x_values[1:] < x_values[:-1]):
            return cannot(f"{len(y_values)} points with an unsorted x: lightspeed needs x non-decreasing; sort them "
                          "to plot them as one")

        uncaptured = _Uncaptured("plot (a large series, drawn as a min/max envelope)")
        fmt_linestyle, fmt_marker, fmt_color = _process_plot_format(fmt) if fmt else (None, None, None)
        label = kwargs.pop("label", None)
        color = kwargs.pop("color", fmt_color)
        for key, value in (("linestyle", kwargs.pop("linestyle", fmt_linestyle)), ("marker", kwargs.pop("marker", fmt_marker))):
            if value not in (None, "None", "none", "", "-", "solid"):
                uncaptured.add(f"{key}={value!r}")
        drawstyle = kwargs.pop("drawstyle", None)
        if drawstyle not in (None, "default"):
            uncaptured.add(f"drawstyle={drawstyle!r}")
        if fill:
            uncaptured.add("fill_color=/fill_alpha= (a large series' band is between its min and max)")
        for key in ("scalex", "scaley"):
            kwargs.pop(key, None)
        uncaptured.keywords(kwargs)

        key = self.dataset.series_key(name)
        path = self.dataset.build_path(key)
        steps = np.diff(x_values) if x_values is not None and len(x_values) > 1 else None
        # A range only where every step is exactly equal (15.3).
        uniform = x_values is None or (steps is not None and steps[0] > 0 and bool(np.all(steps == steps[0])))
        columns = [ss.Column("y", "double")]
        arrays: dict[str, Any] = {"y": y_values}
        step: Any = None
        start: Any = None
        if x_values is None:
            columns.insert(0, ss.Column("x", "double"))
            step, start = 1, 0
        elif uniform and dates is not None:
            step, start = f"{int(steps[0])} {'day' if kind == 'day' else 'ns'}", dates[0]
        elif uniform:
            columns.insert(0, ss.Column("x", "double"))
            step, start = steps[0], x_values[0]
        else:
            columns.insert(0, ss.Column("x", {"day": "date", "instant": "datetime"}.get(kind, "double")))
            arrays["x"] = dates if dates is not None else x_values
        try:
            with ss.RecordingWriter(path, id=key) as out:
                out.table(key, columns=columns, x="x", step=step, start=start)
                out.write(key, arrays)
        except (ss.Error, ValueError) as error:
            return cannot(str(error))
        source = Dataset(out.spec)

        zoom = self._draw_series(source.spec, "y", show_missing=True, label=label, color=color)
        self.dataset.add_written(key, source)
        self._record_series(
            ("written", key), "y", label=label, color=_capturable_color(color) if color is not None else None,
            fill_color=None, fill_alpha=None, target_buckets=None, show_missing=True, dates=kind,
        )
        uncaptured.report()
        return zoom.lines[0]

    # -- images ---------------------------------------------------------------

    @staticmethod
    def _colormap_name(cmap: Any, call: str) -> str:
        """The name of the colormap `cmap` (a name, a Colormap, or None for
        matplotlib's default), refused unless every renderer draws it."""
        if cmap is None:
            cmap = _plt.rcParams["image.cmap"]
        name = cmap if isinstance(cmap, str) else getattr(cmap, "name", None)
        if name not in figo.COLORMAPS:
            raise ValueError(
                f"{call}: colormap {name!r} is not one a figure package draws; use one of "
                f"{', '.join(sorted(figo.COLORMAPS))}"
            )
        return name

    @staticmethod
    def _norm_fields(norm: Any, vmin: Any, vmax: Any, uncaptured: _Uncaptured) -> dict[str, Any]:
        from matplotlib.colors import LogNorm, Normalize

        fields: dict[str, Any] = {"vmin": vmin, "vmax": vmax, "scale": None}
        if norm is None or norm == "linear":
            pass
        elif norm == "log" or isinstance(norm, LogNorm):
            fields["scale"] = "log"
        elif type(norm) is not Normalize:
            uncaptured.add(f"norm={type(norm).__name__} (an image's scale is linear or log)")
            return fields
        if isinstance(norm, Normalize):
            fields["vmin"] = norm.vmin if fields["vmin"] is None else fields["vmin"]
            fields["vmax"] = norm.vmax if fields["vmax"] is None else fields["vmax"]
        return fields

    def _record_image(
        self,
        call: str,
        values: np.ndarray,
        mappable: Any,
        *,
        row_axis: ss.ImageAxis,
        column_axis: ss.ImageAxis,
        name: str | None,
        style: dict[str, Any],
    ) -> None:
        """Writes `values` as an image of a recording of the figure's (as a
        large series is written) and records its artist."""
        if values.size > figo.MAX_IMAGE_CELLS:
            raise ValueError(f"{call}: {values.shape[0]:,} x {values.shape[1]:,} cells is more than an image holds "
                             f"({figo.MAX_IMAGE_CELLS:,}): crop or downsample it before drawing it")
        if style.get("scale") == "log" and style.get("vmin") is None:
            # The format needs a log scale's lower end: the one matplotlib chose.
            style["vmin"] = float(mappable.norm.vmin)
        for key in ("vmin", "vmax"):
            if style.get(key) is not None:
                style[key] = float(style[key])
        key = self.dataset.series_key(name or "image")
        path = self.dataset.build_path(key)
        with ss.RecordingWriter(path, id=key) as out:
            out.image(key, values, row_axis=row_axis, column_axis=column_axis)
        self.dataset.add_written(key, Dataset(out.spec))
        self._recorded.append(_Recorded(_image(key, style), ref=("written", key), preview=mappable))

    @staticmethod
    def _image_values(array: Any) -> np.ndarray:
        if isinstance(array, np.ma.MaskedArray):
            array = array.astype(np.float64).filled(np.nan)
        return np.asarray(array, dtype=np.float64)

    @_visible_when
    @_recorded("imshow")
    def imshow(
        self,
        X: Any,
        cmap: Any = None,
        norm: Any = None,
        *,
        aspect: Any = None,
        interpolation: Any = None,
        alpha: Any = None,
        vmin: float | None = None,
        vmax: float | None = None,
        origin: str | None = None,
        extent: Any = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """`Axes.imshow`, recording a `figo.Image` of a 2-D array: its
        `extent` and `origin` become the image's coordinates (cell centres
        evenly spaced across the extent), and origin "upper" - matplotlib's
        default - turns the y axis upside down, as matplotlib does. RGB(A)
        arrays are drawn in the preview only."""
        array = X if isinstance(X, np.ma.MaskedArray) else np.asarray(X)
        rgb = array.ndim == 3
        if not rgb:
            colormap = self._colormap_name(cmap, "imshow")
        mappable = self.mpl_axes.imshow(
            X, cmap=cmap, norm=norm, aspect=aspect, interpolation=interpolation, alpha=alpha, vmin=vmin, vmax=vmax,
            origin=origin, extent=extent, **kwargs,
        )
        if array.ndim != 2:
            _warn(f"imshow: a {array.ndim}-D array ({'RGB(A) colours' if rgb else 'not an image of values'}) "
                  "is drawn in the preview only: an image artist colours a 2-D array of values")
            return mappable
        uncaptured = _Uncaptured("imshow")
        for key in ("label",):
            kwargs.pop(key, None)
        uncaptured.keywords(kwargs)
        rows, columns = array.shape
        origin = origin if origin is not None else _plt.rcParams["image.origin"]
        left, right, bottom, top = (
            extent if extent is not None
            else (-0.5, columns - 0.5, rows - 0.5, -0.5) if origin == "upper" else (-0.5, columns - 0.5, -0.5, rows - 0.5)
        )
        # Row 0 is at the extent's top for origin "upper", at its bottom for "lower".
        first, last = (top, bottom) if origin == "upper" else (bottom, top)
        column_step = (right - left) / columns
        row_step = (last - first) / rows
        column_axis = ss.ImageAxis(centres=ss.Range(float(left + column_step / 2), float(column_step)))
        row_axis = ss.ImageAxis(centres=ss.Range(float(first + row_step / 2), float(row_step)))
        style = self._norm_fields(norm, vmin, vmax, uncaptured)
        if aspect is None:
            aspect = _plt.rcParams["image.aspect"]
        if aspect not in ("auto", "equal"):
            uncaptured.add(f"aspect={aspect!r} (an image's aspect is 'auto' or 'equal')")
            aspect = None
        if interpolation is None:
            interpolation = _plt.rcParams["image.interpolation"]
        if interpolation not in _IMAGE_INTERPOLATIONS:
            uncaptured.add(f"interpolation={interpolation!r} (an image's is 'nearest' or antialiased, 'auto')")
        if alpha is not None and not _is_number(alpha):
            uncaptured.add("alpha= per cell (an image's alpha is one number)")
            alpha = None
        style.update(
            colormap=colormap, aspect=aspect, alpha=None if alpha is None else float(alpha),
            interpolation=_IMAGE_INTERPOLATIONS.get(interpolation), missing_color=_missing_color(mappable),
        )
        self._record_image("imshow", self._image_values(array), mappable, row_axis=row_axis, column_axis=column_axis,
                           name=name, style=style)
        uncaptured.report()
        return mappable

    @_visible_when
    @_recorded("pcolormesh")
    def pcolormesh(
        self,
        *args: Any,
        alpha: Any = None,
        norm: Any = None,
        cmap: Any = None,
        vmin: float | None = None,
        vmax: float | None = None,
        shading: str | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """`Axes.pcolormesh`, recording a `figo.Image`: `C`'s rows up y and
        its columns across x, placed by `X` and `Y` - 1-D edges (one more
        than the cells) or centres (one each), stored as the image's
        coordinates, numbers or dates. A 2-D `X`/`Y` that is a grid of two
        1-D ones is taken as them; any other mesh is drawn in the preview
        only."""
        colormap = self._colormap_name(cmap, "pcolormesh")
        mappable = self.mpl_axes.pcolormesh(*args, alpha=alpha, norm=norm, cmap=cmap, vmin=vmin, vmax=vmax,
                                            shading=shading, **kwargs)

        def preview_only(reason: str) -> Any:
            _warn(f"pcolormesh: {reason}, so it is drawn in the preview only")
            return mappable

        if len(args) == 1:
            values, x, y = args[0], None, None
        elif len(args) == 3:
            x, y, values = args
        else:
            return preview_only(f"{len(args)} positional arguments are not C or X, Y, C")
        values = values if isinstance(values, np.ma.MaskedArray) else np.asarray(values)
        if values.ndim != 2:
            return preview_only(f"C is {values.ndim}-D (an image artist colours a 2-D array of values)")
        rows, columns = values.shape
        shading = shading if shading is not None else _plt.rcParams["pcolor.shading"]
        if shading == "gouraud":
            return preview_only("gouraud shading blends between cells, which an image does not")

        def one_d(coordinates: Any, along: int) -> np.ndarray | None:
            kind = _date_kind(coordinates)
            array = _date_column(coordinates, "instant") if kind is not None else np.asarray(coordinates)
            if array.ndim == 2:
                # A grid of 1-D coordinates: every row (x) or column (y) the same.
                line = array[0, :] if along == 1 else array[:, 0]
                same = array == (line[np.newaxis, :] if along == 1 else line[:, np.newaxis])
                if not bool(np.all(same)):
                    return None
                array = line
            return array

        def image_axis(coordinates: Any, cells: int, along: int, what: str) -> ss.ImageAxis | str:
            if coordinates is None:
                # matplotlib puts cell i between i and i + 1.
                return ss.ImageAxis(edges=np.arange(cells + 1, dtype=np.float64))
            array = one_d(coordinates, along)
            if array is None:
                return f"{what} is a 2-D mesh, not a grid of one {what} for every cell's column and row"
            if array.dtype.kind == "M":
                array = array.astype("datetime64[ns]")
                if along == 1:
                    self._note_x_dates("instant")
            else:
                array = array.astype(np.float64)
            if len(array) == cells + 1 and shading in ("flat", "auto"):
                return ss.ImageAxis(edges=array)
            if len(array) == cells and shading in ("nearest", "auto"):
                return ss.ImageAxis(centres=array)
            return f"{what} has {len(array)} values for {cells} cells with shading {shading!r}"

        column_axis = image_axis(x, columns, 1, "X")
        row_axis = image_axis(y, rows, 0, "Y")
        for axis in (column_axis, row_axis):
            if isinstance(axis, str):
                return preview_only(axis)
        uncaptured = _Uncaptured("pcolormesh")
        for key in ("label",):
            kwargs.pop(key, None)
        uncaptured.keywords(kwargs)
        style = self._norm_fields(norm, vmin, vmax, uncaptured)
        if alpha is not None and not _is_number(alpha):
            uncaptured.add("alpha= per cell (an image's alpha is one number)")
            alpha = None
        style.update(colormap=colormap, alpha=None if alpha is None else float(alpha),
                     missing_color=_missing_color(mappable))
        self._record_image("pcolormesh", self._image_values(values), mappable, row_axis=row_axis,
                           column_axis=column_axis, name=name, style=style)
        uncaptured.report()
        return mappable

    @_visible_when
    def image(
        self,
        dataset: Any,
        name: str,
        *,
        colormap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        scale: str | None = None,
        colorbar: bool | None = None,
        color_label: str | None = None,
        interpolation: str | None = None,
        aspect: str | None = None,
        alpha: float | None = None,
        missing_color: str | None = None,
    ) -> Any:
        """Image `name` of `dataset` (a recording with `images`; one read
        with `read_dataset`, its `.ssrec` path, or one the script made),
        drawn in the preview as the interactive figure draws it
        (`panel_render.draw_image`) and recorded as a `figo.Image`.
        Returns the preview's matplotlib artist."""
        dataset = as_dataset(dataset)
        if name not in {image.name for image in dataset.spec.images}:
            images = ", ".join(image.name for image in dataset.spec.images) or "none"
            raise ValueError(f"dataset {dataset.id!r} has no image {name!r}; its images: {images}")
        if colormap is not None:
            self._colormap_name(colormap, "image")
        style = dict(colormap=colormap, vmin=vmin, vmax=vmax, scale=scale, interpolation=interpolation,
                     aspect=aspect, alpha=alpha, missing_color=missing_color)
        drawn = panel_render.draw_image(self.mpl_axes, dataset.spec, name, **style)
        if colorbar is not False:
            bar = self.mpl_axes.figure.colorbar(drawn.mappable, ax=self.mpl_axes)
            bar.set_label(drawn.label if color_label is None else color_label)
        if self._added_as is not None:
            _warn(f"image: figure {self._added_as!r} was already built (to_figure, write_figo), so this draws in the preview only")
            return drawn.mappable
        for axis in (image.column_axis for image in dataset.spec.images if image.name == name):
            if axis is not None and axis.dtype == "datetime":
                self._note_x_dates("instant")
        if dataset.path is not None:
            known = self.dataset.shared.get(dataset.id)
            if known is not None and known is not dataset and known.data_sha256 != dataset.data_sha256:
                raise ValueError(f"this figure plots from two different datasets both called {dataset.id!r}")
            self.dataset.shared.setdefault(dataset.id, dataset)
            ref = ("shared", dataset.id)
        else:
            self.dataset.add_declared(dataset)
            ref = ("declared", dataset.id)
        # Its colour bar is said here, not read from the preview.
        self._recorded.append(_Recorded(_image(name, {**style, "colorbar": colorbar, "color_label": color_label}),
                                        ref=ref))
        return drawn.mappable

    # -- stem -----------------------------------------------------------------

    @_visible_when
    @_recorded("stem")
    def stem(
        self,
        *args: Any,
        linefmt: str | None = None,
        markerfmt: str | None = None,
        basefmt: str | None = None,
        bottom: float = 0,
        label: str | None = None,
        orientation: str = "vertical",
        name: str | None = None,
        x_name: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """`Axes.stem`, recording a `figo.Stem`: its colour (from `linefmt`)
        and baseline (`bottom`). matplotlib's baseline line (`basefmt`), a
        marker or line style of its own, and horizontal stems are drawn in
        the preview only."""

        from matplotlib.container import StemContainer

        uncaptured = _Uncaptured("stem")
        if kwargs.get("data") is not None or orientation != "vertical" or not 1 <= len(args) <= 3:
            uncaptured.add("data=" if kwargs.get("data") is not None else f"orientation={orientation!r}")
            uncaptured.report()
            return self.mpl_axes.stem(
                *args, linefmt=linefmt, markerfmt=markerfmt, basefmt=basefmt, bottom=bottom, label=label,
                orientation=orientation, **kwargs,
            )
        kwargs.pop("data", None)
        if len(args) == 1:
            y = _as_sized(args[0])
            x = self._package_x(y)
            x = x if x is not None else self.dataset.index_for(len(y))
        else:
            x, y = _as_sized(args[0]), _as_sized(args[1])
            if len(args) == 3:
                linefmt = args[2]
        _too_many("stem", len(y))
        line_style, _, line_color = _process_plot_format(linefmt) if linefmt else (None, None, None)
        if line_style not in (None, "-"):
            uncaptured.add(f"linefmt={linefmt!r} (a package's stems are solid)")
        if markerfmt is not None:
            uncaptured.add(f"markerfmt={markerfmt!r}")
        if basefmt not in (" ", "", "none", "None"):
            uncaptured.add("the baseline line (basefmt; pass basefmt=' ' to leave it out)")
        captured_color = _capturable_color(line_color) if line_color is not None else None
        uncaptured.keywords(kwargs)

        markerline, stemlines = panel_render.draw_stem(
            self.mpl_axes, x, y, label=label, color=line_color, baseline=float(bottom)
        )
        binding = self._bind("stem", y, None if isinstance(x, _PreviewIndex) else x, (), name=name, x_name=x_name)
        if binding is not None:
            y_col, x_col = binding.y, binding.x
        else:
            if isinstance(x, _PreviewIndex):
                x = self.dataset.index_for(len(y))
            x_col = self._register_x(x, name=x_name if x_name is not None else (f"{name}_x" if name is not None else None))
            y_col = self._register(y, name=name)
        self._recorded.append(_Recorded(figo.Stem(
            data=binding.data if binding is not None else None,
            y=y_col,
            x=x_col or None,
            label=None if label is None else str(label),
            # A baseline of 0 is the format's default.
            baseline=plain(bottom) if bottom else None,
            color=captured_color,
        )))
        self._note_categories(x, y)
        uncaptured.report()
        return StemContainer((markerline, stemlines, None), label=label)

    # -- fill_between ---------------------------------------------------------

    @_recorded("fill_between")
    def fill_between(
        self,
        x: Sequence[float],
        y1: Sequence[float],
        y2: Any = 0,
        where: Any = None,
        interpolate: bool = False,
        step: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Captured as the fill of the line a `plot()` call on this panel
        drew from the same `y1` array object (and the same x): the fill
        down to a constant `y2` that a line's `fill` can express. Anything else
        - a varying `y2`, `where=`, a `y1` no line was drawn from, or one
        two lines were drawn from - is drawn in the preview only, with an
        `CaptureWarning`."""

        reason = None
        target: _Plotted | None = None
        if kwargs.get("data") is not None:
            reason = "data="
        elif where is not None or interpolate:
            reason = "where=/interpolate="
        elif not _is_number(y2):
            reason = "a y2 that is not one number"
        else:
            matches = [plotted for plotted in self._plotted if plotted.y is y1]
            if not matches:
                reason = "a y1 no plot() on this panel drew"
            elif len(matches) > 1:
                reason = f"a y1 {len(matches)} plot() lines drew - which one's fill it is is ambiguous"
            elif matches[0].recorded.artist.fill is not None:
                reason = "a second fill for the same line"
            elif not (matches[0].x is x or np.array_equal(np.asarray(matches[0].x), np.asarray(x))):
                reason = "an x other than its line's"
            else:
                target = matches[0]
        if target is None:
            uncaptured = _Uncaptured("fill_between")
            uncaptured.add(f"the fill ({reason})")
            uncaptured.report()
            return self.mpl_axes.fill_between(x, y1, y2, where=where, interpolate=interpolate, step=step, **kwargs)

        uncaptured = _Uncaptured("fill_between")
        kwargs.pop("data", None)
        kwargs = cbook.normalize_kwargs(kwargs, _mcollections.PolyCollection)
        color = kwargs.pop("color", None)
        facecolor = kwargs.pop("facecolor", None)
        color = color if color is not None else facecolor
        alpha = kwargs.pop("alpha", None)
        label = kwargs.pop("label", None)
        artist = target.recorded.artist
        draw_style = artist.draw_style or "straight"
        if step is not None and _MPL_FILL_STEP_TO_DRAW_STYLE.get(step) != draw_style:
            # The interactive fill follows its line's steps; so does the
            # preview, so the two agree.
            uncaptured.add(f"step={step!r} (the fill follows its line's drawstyle)")
        if alpha is not None and not (_is_number(alpha) and 0.0 <= alpha <= 1.0):
            uncaptured.add(f"alpha={alpha!r}")
            alpha = None
        if label is not None and artist.label is not None and str(label) != artist.label:
            uncaptured.add(f"label={label!r} (the line's label {artist.label!r} labels its fill)")
        elif label is not None:
            artist = dataclasses.replace(artist, label=str(label))
        uncaptured.keywords(kwargs)

        # Matches panel_render.draw_line: the legend's handle follows
        # whichever artist carries the label, so move it from the line (now
        # that it's filled, usually too thin for a legend swatch) onto the
        # fill, which is the one that visually matches the filled color.
        target.mpl_line.set_label(None)
        fill = self.mpl_axes.fill_between(
            x,
            float(y2),
            y1,
            step=panel_render.MPL_FILL_STEPS[draw_style],
            color=color,
            alpha=1.0 if alpha is None else alpha,
            linewidth=0,
            label=artist.label,
        )
        if kwargs:
            fill.set(**kwargs)
        if not target.mpl_line.get_visible():
            _hide(fill)
        # Unset, matplotlib picked the colour; the interactive figure needs it said.
        captured_color = _capturable_color(color) if color is not None else None
        if captured_color is None:
            if color is not None:
                uncaptured.add(f"color={color!r}")
            captured_color = to_hex(fill.get_facecolor()[0], keep_alpha=False)
        target.recorded.artist = dataclasses.replace(
            artist, fill=figo.Fill(color=captured_color, alpha=plain(alpha), baseline=plain(y2)))
        uncaptured.report()
        return fill

    # -- scatter --------------------------------------------------------------

    @_visible_when
    @_recorded("scatter")
    def scatter(
        self,
        x: Sequence[float],
        y: Sequence[float],
        s: Any = None,
        c: Any = None,
        marker: Any = None,
        cmap: Any = None,
        norm: Any = None,
        vmin: float | None = None,
        vmax: float | None = None,
        alpha: Any = None,
        linewidths: Any = None,
        *,
        edgecolors: Any = None,
        plotnonfinite: bool = False,
        label: str | None = None,
        color: Any = None,
        name: str | None = None,
        x_name: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """`Axes.scatter`, recording a `figo.Scatter`: a numeric `c` with a
        value per point becomes its `colorBy` column (viridis, as matplotlib
        defaults to), an `s` with a value per point its `sizeBy` column."""

        if kwargs.get("data") is not None:
            uncaptured = _Uncaptured("scatter")
            uncaptured.add("data=")
            uncaptured.report()
            return self.mpl_axes.scatter(
                x, y, s, c, marker, cmap, norm, vmin, vmax, alpha, linewidths,
                edgecolors=edgecolors, plotnonfinite=plotnonfinite, label=label, color=color, **kwargs,
            )
        kwargs.pop("data", None)
        uncaptured = _Uncaptured("scatter")
        x, y = _as_sized(x), _as_sized(y)
        _too_many("scatter", len(y))
        for alias in ("lw", "linewidth"):
            if alias in kwargs and linewidths is None:
                linewidths = kwargs.pop(alias)
        for alias in ("ec", "edgecolor"):
            if alias in kwargs and edgecolors is None:
                edgecolors = kwargs.pop(alias)
        for alias in ("fc", "facecolor", "facecolors"):
            if alias in kwargs and color is None:
                color = kwargs.pop(alias)

        # Colour: one colour, a value per point (colorBy), or neither.
        colour_source = color if color is not None else c
        captured_color: str | None = None
        color_values: Any = None
        if colour_source is not None:
            as_array = np.asarray(colour_source) if not isinstance(colour_source, str) else None
            if (
                color is None
                and as_array is not None
                and as_array.ndim == 1
                and as_array.dtype.kind in "fiu"
                and len(as_array) == len(x)
            ):
                color_values = c
                if cmap not in (None, "viridis"):
                    uncaptured.add(f"cmap={cmap!r} (the interactive figure uses viridis)")
            else:
                captured_color = _capturable_color(colour_source)
                if captured_color is None:
                    uncaptured.add("per-point colours")
        for key, value in (("norm", norm), ("vmin", vmin), ("vmax", vmax)):
            if value is not None:
                uncaptured.add(f"{key}={value!r}")

        # Size: one size, a value per point (sizeBy), or the default.
        captured_size: float | None = None
        size_values: Any = None
        if s is not None:
            if _is_number(s) and s > 0:
                captured_size = float(s)
            elif not _is_number(s) and np.ndim(s) == 1 and len(s) == len(x):
                size_values = s
            else:
                uncaptured.add(f"s={s!r}")

        captured_marker = None if marker is None else marker
        captured_marker = _capturable_marker(captured_marker, uncaptured)
        captured_alpha = alpha if alpha is not None and _is_number(alpha) and 0.0 <= alpha <= 1.0 else None
        if alpha is not None and captured_alpha is None:
            uncaptured.add("alpha (a package's scatter takes one alpha)")
        captured_edge_color = _capturable_color(edgecolors) if edgecolors is not None else None
        if edgecolors is not None and captured_edge_color is None:
            uncaptured.add(f"edgecolors={edgecolors!r}")
        captured_edge_width = linewidths if linewidths is not None and _is_number(linewidths) and linewidths >= 0 else None
        if linewidths is not None and captured_edge_width is None:
            uncaptured.add("linewidths (a package's scatter takes one edge width)")
        if plotnonfinite:
            uncaptured.add("plotnonfinite=True")
        uncaptured.keywords(kwargs)

        # The preview first, drawn the way figo.mpl.draw will draw what was
        # captured, then everything that was not, on top.
        collection = panel_render.draw_scatter(
            self.mpl_axes,
            x,
            y,
            label=label,
            color=captured_color,
            marker=marker,
            alpha=captured_alpha,
            size=24.0 if s is None else s,
            edge_color=captured_edge_color,
            edge_width=captured_edge_width,
            color_values=color_values,
        )
        overrides: dict[str, Any] = dict(kwargs)
        if colour_source is not None and captured_color is None and color_values is None:
            overrides["facecolor"] = colour_source
        if cmap is not None and color_values is not None:
            overrides["cmap"] = cmap
        if norm is not None:
            overrides["norm"] = norm
        if alpha is not None and captured_alpha is None:
            overrides["alpha"] = alpha
        if edgecolors is not None and captured_edge_color is None:
            overrides["edgecolor"] = edgecolors
        if linewidths is not None and captured_edge_width is None:
            overrides["linewidth"] = linewidths
        if overrides:
            collection.set(**overrides)
        if vmin is not None or vmax is not None:
            collection.set_clim(vmin, vmax)

        binding = self._bind("scatter", y, x, (color_values, size_values), name=name, x_name=x_name)
        if binding is not None:
            y_col, x_col = binding.y, binding.x
            color_by, size_by = binding.extras
        else:
            x_col = self._register_x(x, name=x_name if x_name is not None else (f"{name}_x" if name is not None else None))
            y_col = self._register(y, name=name)
            color_by = self._register(color_values, name=f"{name}_color" if name else None) if color_values is not None else None
            size_by = self._register(size_values, name=f"{name}_size" if name else None) if size_values is not None else None
        self._recorded.append(_Recorded(figo.Scatter(
            data=binding.data if binding is not None else None,
            y=y_col,
            x=x_col or None,
            label=None if label is None else str(label),
            color=captured_color,
            color_by=color_by or None,
            size_by=size_by or None,
            marker=captured_marker,
            alpha=plain(captured_alpha),
            size=plain(captured_size),
            edge_color=captured_edge_color,
            edge_width=plain(captured_edge_width),
        ), preview=collection))
        self._note_categories(x, y)
        uncaptured.report()
        return collection

    # -- decorators -----------------------------------------------------------

    def _decorator_style(self, kwargs: dict[str, Any], uncaptured: _Uncaptured, *, patch: bool) -> dict[str, Any]:
        kwargs.pop("data", None)
        normalized = cbook.normalize_kwargs(kwargs, _mpatches.Patch if patch else _mlines.Line2D)
        kwargs.clear()
        kwargs.update(normalized)
        color = kwargs.pop("color", None)
        if patch and color is None:
            color = kwargs.pop("facecolor", None)
        style: dict[str, Any] = {"label": kwargs.pop("label", None)}
        captured_color = _capturable_color(color) if color is not None else None
        if color is not None and captured_color is None:
            uncaptured.add(f"color={color!r}")
            kwargs["color"] = color
        style["color"] = captured_color
        alpha = kwargs.pop("alpha", None)
        if alpha is not None and not (_is_number(alpha) and 0.0 <= alpha <= 1.0):
            uncaptured.add(f"alpha={alpha!r}")
            kwargs["alpha"] = alpha
            alpha = None
        style["alpha"] = alpha
        if not patch:
            linewidth = kwargs.pop("linewidth", None)
            if linewidth is not None and not (_is_number(linewidth) and linewidth > 0):
                uncaptured.add(f"linewidth={linewidth!r}")
                kwargs["linewidth"] = linewidth
                linewidth = None
            style["linewidth"] = linewidth
        uncaptured.keywords({key: value for key, value in kwargs.items() if key not in ("color", "alpha", "linewidth")})
        return style

    @_recorded("axvspan")
    def axvspan(self, xmin: float, xmax: float, ymin: float = 0, ymax: float = 1, **kwargs: Any) -> Any:
        uncaptured = _Uncaptured("axvspan")
        if (ymin, ymax) != (0, 1):
            uncaptured.add("the span (ymin=/ymax= other than the full height)")
            uncaptured.report()
            return self.mpl_axes.axvspan(xmin, xmax, ymin, ymax, **kwargs)
        style = self._decorator_style(kwargs, uncaptured, patch=True)
        xmin, xmax = self._x_number(xmin), self._x_number(xmax)
        artist = panel_render.draw_vspan_decorator(self.mpl_axes, (xmin, xmax), **style)
        if kwargs:
            artist.set(**kwargs)
        self.actions.append(_XWindow("window", xmin, xmax, style))
        uncaptured.report()
        return artist

    @_recorded("axhspan")
    def axhspan(self, ymin: float, ymax: float, xmin: float = 0, xmax: float = 1, **kwargs: Any) -> Any:
        uncaptured = _Uncaptured("axhspan")
        if (xmin, xmax) != (0, 1):
            uncaptured.add("the span (xmin=/xmax= other than the full width)")
            uncaptured.report()
            return self.mpl_axes.axhspan(ymin, ymax, xmin, xmax, **kwargs)
        style = self._decorator_style(kwargs, uncaptured, patch=True)
        artist = panel_render.draw_hspan_decorator(self.mpl_axes, (ymin, ymax), **style)
        if kwargs:
            artist.set(**kwargs)
        self.actions.append(_span(figo.YSpan, axis_range("y", ymin, ymax), style))
        uncaptured.report()
        return artist

    @_recorded("axvline")
    def axvline(self, x: float = 0, ymin: float = 0, ymax: float = 1, **kwargs: Any) -> Any:
        uncaptured = _Uncaptured("axvline")
        if (ymin, ymax) != (0, 1):
            uncaptured.add("the line (ymin=/ymax= other than the full height)")
            uncaptured.report()
            return self.mpl_axes.axvline(x, ymin, ymax, **kwargs)
        style = self._decorator_style(kwargs, uncaptured, patch=False)
        x = self._x_number(x)
        artist = panel_render.draw_vspan_decorator(self.mpl_axes, (x, x), **style)
        if kwargs:
            artist.set(**kwargs)
        self.actions.append(_XWindow("window", x, x, style))
        uncaptured.report()
        return artist

    @_recorded("axhline")
    def axhline(self, y: float = 0, xmin: float = 0, xmax: float = 1, **kwargs: Any) -> Any:
        uncaptured = _Uncaptured("axhline")
        if (xmin, xmax) != (0, 1):
            uncaptured.add("the line (xmin=/xmax= other than the full width)")
            uncaptured.report()
            return self.mpl_axes.axhline(y, xmin, xmax, **kwargs)
        style = self._decorator_style(kwargs, uncaptured, patch=False)
        artist = panel_render.draw_hspan_decorator(self.mpl_axes, (y, y), **style)
        if kwargs:
            artist.set(**kwargs)
        self.actions.append(_span(figo.YSpan, axis_range("y", y, y), style))
        uncaptured.report()
        return artist

    # -- limits, labels, scales -------------------------------------------

    @_recorded("set_xlim")
    def set_xlim(self, *args: Any, **kwargs: Any) -> Any:
        """`Axes.set_xlim` in any of its forms - `(0, 1)`, `((0, 1))`,
        `left=0` - recording the limits it leaves the axes with."""

        result = self.mpl_axes.set_xlim(*args, **kwargs)
        if any(_date_number(value) is not None for value in (*args, *kwargs.values())) or (
            args and not _is_number(args[0]) and args[0] is not None
            and any(_date_number(value) is not None for value in np.ravel(np.asarray(args[0], dtype=object)))
        ):
            self.x_time = True
        lower, upper = self.mpl_axes.get_xlim()
        self.actions.append(_XWindow("limits", float(lower), float(upper), {}))
        return result

    @_recorded("set_ylim")
    def set_ylim(self, *args: Any, **kwargs: Any) -> Any:
        result = self.mpl_axes.set_ylim(*args, **kwargs)
        lower, upper = self.mpl_axes.get_ylim()
        self.actions.append(_YLimits(axis_range("y", float(lower), float(upper))))
        return result

    def _set_text(self, call: str, value: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        uncaptured = _Uncaptured(call)
        if args:
            uncaptured.add(", ".join(repr(arg) for arg in args))
        uncaptured.keywords(kwargs)
        result = getattr(self.mpl_axes, call)(value, *args, **kwargs)
        uncaptured.report()
        return result

    @_recorded("set_xlabel")
    def set_xlabel(self, xlabel: Any, *args: Any, **kwargs: Any) -> Any:
        self.x_label = str(xlabel)
        return self._set_text("set_xlabel", xlabel, args, kwargs)

    @_recorded("set_ylabel")
    def set_ylabel(self, ylabel: Any, *args: Any, **kwargs: Any) -> Any:
        self.y_label = str(ylabel)
        return self._set_text("set_ylabel", ylabel, args, kwargs)

    @_recorded("set_title")
    def set_title(self, label: Any, *args: Any, **kwargs: Any) -> Any:
        self.title = str(label)
        return self._set_text("set_title", label, args, kwargs)

    def _set_scale(self, call: str, value: Any, kwargs: dict[str, Any]) -> str:
        uncaptured = _Uncaptured(call)
        getattr(self.mpl_axes, call)(value, **kwargs)
        scale = value if value in _AXIS_SCALES else None
        if scale is None:
            uncaptured.add(f"the {value!r} scale (a package's axes are linear or log)")
            scale = "linear"
        uncaptured.keywords(kwargs)
        uncaptured.report()
        return scale

    @_recorded("set_yscale")
    def set_yscale(self, value: Any, **kwargs: Any) -> None:
        self.y_scale = self._set_scale("set_yscale", value, kwargs)

    @_recorded("set_xscale")
    def set_xscale(self, value: Any, **kwargs: Any) -> None:
        self.x_scale = self._set_scale("set_xscale", value, kwargs)

    @_recorded("legend")
    def legend(self, *args: Any, **kwargs: Any) -> Any:
        """Whether a panel has a legend carries over; where it sits and how it
        looks do not - the interactive figure places it itself."""

        uncaptured = _Uncaptured("legend")
        if args:
            uncaptured.add("handles/labels given to legend()")
        uncaptured.keywords(kwargs)
        result = self.mpl_axes.legend(*args, **kwargs)
        uncaptured.report()
        return result

    def grid(self, *args: Any, **kwargs: Any) -> Any:
        return self.mpl_axes.grid(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        # Anything not explicitly captured above (text, annotate, bar, hist,
        # tick_params, twinx, ...) passes straight through to the real Axes:
        # it draws for real - an existing debug script keeps working
        # untouched, wrapped or not - it just isn't recorded as a figo
        # artist. __getattr__ only fires once normal lookup (this class's
        # own methods, then instance attributes) has already failed, so this
        # never shadows anything defined above.
        if name == "mpl_axes":
            # Not set yet (a copy or unpickle in progress): don't recurse.
            raise AttributeError(name)
        attribute = getattr(self.mpl_axes, name)
        if name in _PREVIEW_ONLY_2D:
            @functools.wraps(attribute)
            def preview_only(*args: Any, **kwargs: Any) -> Any:
                _warn(f"{name}: the interactive figure has no {name}, so it is drawn in the preview only "
                      "(imshow and pcolormesh of a 2-D array are recorded as images)")
                return attribute(*args, **kwargs)

            return preview_only
        return attribute

    @staticmethod
    def _with_colorbar(artist: Any, preview: Any) -> Any:
        """A per-point-coloured scatter, or an imshow/pcolormesh image, has a
        colour bar in the interactive figure exactly when the script gave it
        one (`fig.colorbar(sc)`), labelled as the script labelled it."""

        if preview is None or (isinstance(artist, figo.Scatter) and artist.color_by is None):
            return artist
        colorbar = getattr(preview, "colorbar", None)
        if colorbar is None:
            return dataclasses.replace(artist, colorbar=False)
        label = colorbar.ax.get_ylabel() if colorbar.orientation == "vertical" else colorbar.ax.get_xlabel()
        return dataclasses.replace(artist, colorbar=True, color_label=label)

    def to_panel(self, *, id: str | None = None, data: str | None = None, height: float | None = None,
                 written: str | None = None) -> figo.Panel:
        """This panel as figo's model, called `id` unless it was given a
        `panel_id` of its own, bound to the package dataset its arrays went
        into - `data`, or the `dataset_id` its `CapturingDataset` was given.
        A column of another length than the dataset's first goes into that
        length's own dataset (see `CapturingDataset.partition`), and each
        artist on it says so. The recordings capture wrote (large series,
        images) are `<written>-<key>`, `written` being the figure's dataset
        id (`data` when not given)."""

        data = data if data is not None else self.dataset.dataset_id
        if data is None:
            raise ValueError(
                "to_panel needs the dataset id - pass data=, or build the figure first (to_figure sets it)"
            )
        panel_id = self.panel_id or id
        if panel_id is None:
            raise ValueError("to_panel needs the panel's id - pass id=, or give the panel a panel_id")
        written = written if written is not None else data

        def bound(recorded: _Recorded) -> Any:
            artist = self._with_colorbar(recorded.artist, recorded.preview)
            if recorded.ref is not None:
                return dataclasses.replace(artist, data=self.dataset.series_dataset_id(recorded.ref, written))
            if artist.data is not None:
                return artist  # a dataset's column
            return dataclasses.replace(artist, data=self.dataset.dataset_of(artist.y, data))

        limits: dict[str, figo.Range] = {}
        decorations = []
        for action in self.actions:
            if isinstance(action, _XWindow):
                # On a time axis the bounds are written as UTC instants.
                lower, upper = ((_utc_text(action.lower), _utc_text(action.upper)) if self.x_time
                                else (action.lower, action.upper))
                if action.kind == "limits":
                    limits["x"] = axis_range("x", lower, upper)
                else:
                    decorations.append(_span(figo.XSpan, axis_range("x", lower, upper), action.style))
            elif isinstance(action, _YLimits):
                limits["y"] = action.range
            else:
                decorations.append(action)

        def axis(name: str, categories: Any, inverted: bool, time: bool, scale: str, label: str | None,
                 share_group: str | None) -> figo.Axis:
            common = {"label": label, "share_group": share_group, "inverted": True if inverted else None}
            shown = limits.get(name)
            if categories is not None:
                if shown is not None:
                    raise ValueError("a discrete axis takes no limits")
                return figo.DiscreteAxis(**common, categories=categories or None)
            shown = None if shown is None else ordered(shown)
            if time:
                return figo.TimeAxis(**common, limits=shown, calendar=_CALENDARS.get(self.x_date_kind or "instant"))
            return figo.ContinuousAxis(**common, limits=shown, scale="log" if scale == "log" else None)

        # An axis turned upside down (imshow's origin "upper", invert_yaxis()) stays so.
        x_axis = axis("x", _axis_categories(self.mpl_axes.xaxis) or self.x_categories, self.mpl_axes.xaxis_inverted(),
                      self.x_time, self.x_scale, self.x_label, self.share_x)
        y_axis = axis("y", _axis_categories(self.mpl_axes.yaxis) or self.y_categories, self.mpl_axes.yaxis_inverted(),
                      False, self.y_scale, self.y_label, self.share_y)
        height = height if height is not None else self.height
        return figo.Panel(
            id=panel_id,
            x=x_axis,
            y=y_axis,
            artists=[bound(recorded) for recorded in self._recorded],
            decorations=decorations,
            title=self.title,
            legend=None if self.mpl_axes.get_legend() is not None else False,
            height=plain(height),
            frame=None if self.frame is None else figo.Frame(
                **dict(zip(("left", "bottom", "width", "height"), (plain(value) for value in self.frame)))),
        )


def _image(name: str, style: dict[str, Any]) -> figo.Image:
    """An image of `name` (a recording's image), drawn as `style` says, as
    figo's model; its dataset is bound when its panel is made."""
    return figo.Image(data=None, image=name, **{key: plain(value) if key in ("vmin", "vmax", "alpha") else value
                                                for key, value in style.items()})


def _span(cls: Any, range_: figo.Range, style: dict[str, Any]) -> Any:
    """A span or line (`figo.XSpan` or `figo.YSpan`) over `range_`, drawn as a
    decorator's `style` (`_decorator_style`) says."""
    return cls(range=range_, label=style.get("label"), color=style.get("color"), alpha=plain(style.get("alpha")),
               line_width=plain(style.get("linewidth")))


class CapturingFigure:
    """The `(fig, axes)` pair `subplots()` below gives: a real matplotlib
    `Figure` plus every one of its Axes already wrapped as a `CapturingAxes`.

    `configure()` sets what the figure is (its id, title, caption, ...);
    `view()` adds views of it; `to_figure()` builds figo's model of it and
    `write_figo(path)` writes it as a figure package. Anything else is the
    matplotlib figure's (`savefig`, `tight_layout`, `suptitle`, ...).
    """

    def __init__(
        self,
        mpl_figure: Any,
        panels: list[CapturingAxes],
        *,
        dataset: "CapturingDataset | None" = None,
    ) -> None:
        self.mpl_figure = mpl_figure
        self.panels = panels
        # The in-memory registry behind this figure's data. Two figures
        # built from the same CapturingDataset (pass it to both their
        # subplots() calls) share their data and their dataset_id - see
        # that class.
        self.dataset = dataset if dataset is not None else (panels[0].dataset if panels else CapturingDataset())
        self.id: str | None = None
        self.title: str | None = None
        self.caption: str | None = None
        self.size: Any | None = None
        # Height over width of the `figsize` it was made with, if any: its
        # size when `configure` gives none.
        self.figsize_aspect: float | None = None
        self.provenance: Any | None = None
        # Forms of controls shown with the figure (`figo.Form`s): nothing
        # matplotlib draws, so they are given here rather than captured.
        self.forms: list[Any] = []
        # The views registered with `view(...)`, in order.
        self.views: list[Any] = []

    def _follow_the_real_figure(self) -> None:
        """Takes what the matplotlib figure itself says - however its Axes
        were made (`subplots()`, or `plt.subplot()` under `capture()`) - about
        the panels' order, which axes are linked, and their heights."""

        order = {id(axes): index for index, axes in enumerate(self.mpl_figure.axes)}
        self.panels.sort(key=lambda panel: order.get(id(panel.mpl_axes), len(order)))
        by_axes = {id(panel.mpl_axes): panel for panel in self.panels}
        for panel in self.panels:
            x_linked = [by_axes[id(a)] for a in panel.mpl_axes.get_shared_x_axes().get_siblings(panel.mpl_axes) if id(a) in by_axes]
            if len(x_linked) > 1 and all(isinstance(p.share_x, _AutomaticGroup) and p.share_x.startswith("panel-")
                                         for p in x_linked):
                group = min(p.share_x for p in x_linked)
                for linked in x_linked:
                    linked.share_x = group
            y_linked = [by_axes[id(a)] for a in panel.mpl_axes.get_shared_y_axes().get_siblings(panel.mpl_axes) if id(a) in by_axes]
            if len(y_linked) > 1 and all(p.share_y is None for p in y_linked):
                group = _AutomaticGroup(f"share-y-{next(_share_counter)}")
                for linked in y_linked:
                    linked.share_y = group
            spec = panel.mpl_axes.get_subplotspec()
            if spec is not None:
                # The figure's own grid: a colour bar nests the panel in a grid of its own.
                spec = spec.get_topmost_subplotspec()
            if panel.height is None and spec is not None:
                ratios = spec.get_gridspec().get_height_ratios()
                # Equal ratios (matplotlib's default) are figo's default too.
                if ratios is not None and len(set(ratios)) > 1:
                    panel.height = float(ratios[spec.rowspan.start])

    def _needs_frames(self) -> bool:
        """A single column is stacked, as figo.mpl.draw stacks panels; anything
        else - a grid, or Axes placed by hand - keeps matplotlib's layout."""

        for panel in self.panels:
            spec = panel.mpl_axes.get_subplotspec()
            if spec is None or spec.get_gridspec().ncols > 1:
                return True
        return False

    def place_panels(self) -> None:
        """Sets each panel's `frame` to where matplotlib laid it out - after
        any `tight_layout()` or layout engine. A colour bar goes beside the
        frame in the interactive figure, as it does here."""

        self.mpl_figure.draw_without_rendering()
        for panel in self.panels:
            left, bottom, width, height = panel.mpl_axes.get_position().bounds
            panel.frame = (float(left), float(bottom), float(width), float(height))

    @property
    def dataset_id(self) -> str | None:
        return self.dataset.dataset_id

    @dataset_id.setter
    def dataset_id(self, value: str | None) -> None:
        self.dataset.dataset_id = value

    def name_for(self, values: Sequence[Any]) -> str:
        """The column name this figure's dataset registered `values` under -
        see `CapturingDataset.name_for`. Only needed for something that still
        wants the name explicitly (a hand-built `Panel`, say); a second
        figure built from the same `CapturingDataset` (passed to both
        figures' `subplots()` calls) resolves this on its own, since
        plotting the same array object there already dedupes to this name.
        """

        return self.dataset.name_for(values)

    def configure(
        self,
        *,
        id: str | None = None,
        title: str | None = None,
        caption: str | None = None,
        size: Any | None = None,
        dataset_id: str | None = None,
        provenance: Any | None = None,
        forms: Sequence[Any] | None = None,
    ) -> "CapturingFigure":
        """Set what the figure is: its id, title, captions, size, dataset, provenance and forms.

        `caption` is shown with the figure and in the table of figures;
        `size` is a `figo.Size` and `forms` are `figo.Form`s.

        A form's controls made with `parameter.dropdown()`/`.slider()`, like
        `visible_when=parameter.when(...)` matches, bring their parameters:
        adding the figure adds them, and its package carries them.
        """
        if id is not None:
            self.id = id
        if forms is not None:
            self.forms = list(forms)
        if title is not None:
            self.title = title
        if caption is not None:
            self.caption = caption
        if size is not None:
            self.size = size
        if dataset_id is not None:
            self.dataset_id = dataset_id
        if provenance is not None:
            self.provenance = provenance
        return self

    def panel_ids(self) -> list[str]:
        """The id of each panel, in order, as the figure carries it: its own
        `panel_id`, or one named after the figure. Needs the figure's id."""
        if self.id is None:
            raise ValueError("the figure has no id yet - call configure(id=...) first")
        return [panel.panel_id or panel_axes_id(self.id, number) for number, panel in enumerate(self.panels, start=1)]

    def view(self, id: str) -> Any:
        """A new view of this figure, called `id`, registered on it - `.xlim()`,
        `.shade_regions()`, `.hline()`, `.arrow()`, ... chained - which travels
        with the figure into its package or report. Needs `configure(id=...)`
        first. Its methods take `panel=`: a panel's number, from 1, or its id."""
        if self.id is None:
            raise ValueError("view() needs this figure's id - call configure(id=...) first")
        view = ViewBuilder(self.id, id)
        self.views.append(view)
        unique_views(self.views, self.id)
        return view

    def savefig(self, path: Any, **kwargs: Any) -> None:
        self.mpl_figure.savefig(path, **kwargs)

    def write_figo(self, path: str | Path, *, preview: Preview | None = None) -> Path:
        """Write this figure as a figure package, replacing what is there:
        one figure, compiled, in a file of its own, which a report adds
        without this script or matplotlib. Returns `path`.

        `path` ends `.figo` (a zip, holding every file its datasets read) or
        `.figof` (a folder, which names the files the script read where they
        are). `configure(id=..., title=...)` first. It holds the views
        registered (`fig.view("id")`), or with none one plain view with the
        figure's id. `preview` (`Preview()` when unset) says how its
        preview.png is drawn: from the package, as any reader draws it.
        What the format refuses is a `figo.Error`.
        """
        from .write import write_figo

        return write_figo(self.to_figure(), path, preview=preview)

    def to_figure(self) -> Any:
        """The figure as figo's model, ready to add or write
        (`writer.FigureParts`): its panels, bound to the datasets their
        columns went into (`<dataset_id>`, `<dataset_id>-n<length>` for
        another length, and `<dataset_id>-<key>` for what capture wrote),
        with share groups named after the figure; its views, forms and
        the control parameters they use. Calls made on its axes after this
        draw on the preview only, with a warning."""
        if self.id is None or self.title is None:
            raise ValueError("the figure needs an id and a title: configure(id=..., title=...)")
        if self.dataset_id is None:
            # Written back, so another figure sharing this CapturingDataset
            # draws from the same datasets.
            self.dataset_id = f"{self.id}-data"
        dataset_id = self.dataset_id
        if any(panel.dataset is not self.dataset for panel in self.panels):
            raise ValueError(f"figure {self.id!r}: its panels capture into different CapturingDatasets; build them "
                             "with one subplots() call, or pass the same dataset= to each")
        self._follow_the_real_figure()
        if self._needs_frames():
            self.place_panels()
        captured = self.dataset
        datasets = [*captured.csv_datasets(dataset_id, provenance=self.provenance),
                    *captured.series_datasets(dataset_id)]
        shared = list(captured.shared.values())
        # A figure that captured no columns of its own - everything it plots
        # is a shared dataset's - has no `<id>-data` to stand in for its panels.
        panel_data = dataset_id if captured.columns or not shared else shared[0].id
        size = self.size
        if size is None and self.figsize_aspect is not None:
            size = figo.Size(aspect=self.figsize_aspect)
        parameters: dict[str, Any] = {}
        for panel in self.panels:
            parameters.update(panel.control_parameters)
        panels = [panel.to_panel(id=panel_id, data=panel_data, written=dataset_id)
                  for panel, panel_id in zip(self.panels, self.panel_ids())]
        figure = figo.Figure(id=self.id, title=self.title, caption=self.caption, size=size,
                             panels=_named_share_groups(self.id, panels), forms=self.forms)
        figure = lowered(figure, parameters)
        for panel in self.panels:
            panel._added_as = self.id
        panel_ids = [panel.id for panel in figure.panels]
        return FigureParts(figure=figure, views=tuple(view.build(panel_ids) for view in self.views),
                           parameters=tuple(parameter.build() for parameter in parameters.values()),
                           datasets=tuple(datasets), shared=tuple(shared))

    def __getattr__(self, name: str) -> Any:
        # Same passthrough as CapturingAxes: fig.tight_layout(), fig.suptitle(...),
        # fig.subplots_adjust(...) and the like just work, unrecorded.
        if name == "mpl_figure":
            raise AttributeError(name)
        return getattr(self.mpl_figure, name)


def _named_share_groups(figure_id: str, panels: Sequence[figo.Panel]) -> list[figo.Panel]:
    """The panels with each share group capture named itself made
    `<figure id>-share-<n>`, in the order the panels name them."""
    renamed: dict[str, str] = {}

    def named(axis: Any) -> Any:
        if not isinstance(axis.share_group, _AutomaticGroup):
            return axis
        name = renamed.setdefault(axis.share_group, f"{figure_id}-share-{len(renamed) + 1}")
        return dataclasses.replace(axis, share_group=name)

    return [dataclasses.replace(panel, x=named(panel.x), y=named(panel.y)) for panel in panels]


def _share_groups(nrows: int, ncols: int, share: Any, share_name: str | None, *, axis: str) -> np.ndarray:
    """Each panel's share group on one axis, as matplotlib's `sharex`/
    `sharey` links them: all panels (`True`/`"all"`), each column
    (`"col"`), each row (`"row"`), or none (`False`/`"none"`, unless
    `share_name` names one group for all). An unshared x-axis gets a group
    of its own, since a figo x-axis with none joins every other; an
    unshared y-axis is left with none."""

    token = next(_share_counter)
    base = share_name if share_name is not None else f"share-{axis}-{token}"
    named = str if share_name is not None else _AutomaticGroup
    groups = np.empty((nrows, ncols), dtype=object)
    for row in range(nrows):
        for column in range(ncols):
            if share is True or share == "all":
                groups[row, column] = named(base)
            elif share == "col":
                groups[row, column] = named(f"{base}-col{column}")
            elif share == "row":
                groups[row, column] = named(f"{base}-row{row}")
            elif share_name is not None:
                groups[row, column] = share_name
            elif axis == "x":
                groups[row, column] = _AutomaticGroup(f"panel-{token}-{row}-{column}")
            else:
                groups[row, column] = None
    return groups


def subplots(
    nrows: int = 1,
    ncols: int = 1,
    *,
    sharex: bool | str = False,
    sharey: bool | str = False,
    x_group: str | None = None,
    y_group: str | None = None,
    squeeze: bool = True,
    dataset: "CapturingDataset | None" = None,
    **kwargs: Any,
) -> tuple[CapturingFigure, Any]:
    """`plt.subplots()`, with every returned Axes wrapped as a `CapturingAxes`.

    Returns matplotlib's own shape - a single Axes, or a numpy array of them
    squeezed as `nrows`/`ncols`/`squeeze` say - so existing code
    (`fig, (ax1, ax2) = subplots(2, 1)`, `axs[0, 1]`, `axs.flat`) is
    unaffected. `sharex`/`sharey` link the panels' axes in the real figure
    as they do in matplotlib (`True`, `"col"`, `"row"`); `x_group`/
    `y_group` name that group, the axes' `share_group` (a panel with an
    x axis in a named group pans and zooms with the others in it). A single column's `height_ratios`
    become the panels' heights; a grid of more than one column keeps the
    layout matplotlib gives it, each panel placed where the preview has it.

    `figsize` sets the figure's aspect (height over width) as well as the
    preview's; its width is the column's, as for any figure, unless
    `configure(size=...)` says otherwise.

    `dataset`, given, is a `CapturingDataset` this figure's panels register
    their arrays into instead of a fresh one - pass the same `CapturingDataset`
    to two `subplots()` calls to make those two figures share their data
    (and, once built, their `dataset_id`) rather than each
    capturing its own copy. Left unset, a new one is created.
    """

    mpl_fig, mpl_axes = _REAL_SUBPLOTS(nrows, ncols, sharex=sharex, sharey=sharey, squeeze=False, **kwargs)

    uncaptured = _Uncaptured("subplots")
    height_ratios = kwargs.get("height_ratios") or (kwargs.get("gridspec_kw") or {}).get("height_ratios")

    x_groups = _share_groups(nrows, ncols, sharex, x_group, axis="x")
    y_groups = _share_groups(nrows, ncols, sharey, y_group, axis="y")
    dataset = dataset if dataset is not None else CapturingDataset()
    wrapped = np.empty((nrows, ncols), dtype=object)
    panels: list[CapturingAxes] = []
    for row in range(nrows):
        for column in range(ncols):
            panel = CapturingAxes(mpl_axes[row, column], dataset=dataset, share_x=x_groups[row, column])
            panel.share_y = y_groups[row, column]
            if height_ratios is not None and ncols == 1:
                panel.height = float(height_ratios[row])
            wrapped[row, column] = panel
            panels.append(panel)
    uncaptured.report()

    capturing_fig = CapturingFigure(mpl_fig, panels, dataset=dataset)
    if kwargs.get("figsize") is not None:
        width, height = kwargs["figsize"]
        capturing_fig.figsize_aspect = float(height) / float(width)
    if squeeze:
        return capturing_fig, wrapped.item() if wrapped.size == 1 else wrapped.squeeze()
    return capturing_fig, wrapped


@contextlib.contextmanager
def capture() -> Iterator[list[CapturingFigure]]:
    """Turns an existing, unmodified matplotlib debug script into one that
    also records figures, with no change inside the block at all:

        import figo.mpl

        with figo.mpl.capture() as figures:
            fig, ax = plt.subplots()          # literally unmodified
            ax.plot(x, y, "r--")              # literally unmodified
            plt.show()                        # still works - real Axes underneath

        figures[0].configure(id="...", title="...").write_figo("figure.figo")

    Patches `plt.subplots` for the block's duration only, to return the same
    `(CapturingFigure, wrapped axes)` pair `subplots()` above does; any other
    matplotlib call the script makes (`ax.text`, `fig.tight_layout`,
    `plt.show`, ...) is untouched, including `plt.show()` - the Figure/Axes
    `subplots()` builds underneath are the real ones pyplot already tracks,
    wrapped or not. Yields the `CapturingFigure`s produced, in creation
    order, so you can pick which ones (if any) to keep
    afterwards - the rest stay exactly what they were: plots you looked at
    while debugging.

    pyplot's own drawing functions (`plt.plot`, `plt.scatter`, `plt.xlim`,
    `plt.title`, ...) are captured too, on whatever Axes is current - so
    `plt.figure(); plt.subplot(211); plt.plot(...)` scripts work as well.
    Axes capture cannot see - made with `fig.add_subplot()`/`fig.add_axes()`
    and drawn on directly, or a `twinx()` - still draw, and an
    `CaptureWarning` at the end of the block says they were left out.
    """

    captured: list[CapturingFigure] = []
    wrappers: dict[int, CapturingAxes] = {}
    figures: dict[int, CapturingFigure] = {}
    figures_before = set(_plt.get_fignums())

    def adopt(fig: CapturingFigure) -> None:
        captured.append(fig)
        figures[id(fig.mpl_figure)] = fig
        for panel in fig.panels:
            wrappers[id(panel.mpl_axes)] = panel

    def patched_subplots(*args: Any, **kwargs: Any) -> Any:
        fig, axes = subplots(*args, **kwargs)
        adopt(fig)
        return fig, axes

    def current_axes() -> CapturingAxes | None:
        """The CapturingAxes for pyplot's current Axes, wrapping it (and its
        figure) the first time - so `plt.figure(); plt.subplot(211);
        plt.plot(...)` is captured too. None for a twin (`twinx`), which
        overlays another panel rather than being one."""

        axes = _plt.gca()
        wrapper = wrappers.get(id(axes))
        if wrapper is not None:
            return wrapper
        if any(other is not axes and other.get_position().bounds == axes.get_position().bounds for other in axes.figure.axes):
            return None
        fig = figures.get(id(axes.figure))
        if fig is None:
            fig = CapturingFigure(axes.figure, [], dataset=CapturingDataset())
            adopt(fig)
        wrapper = CapturingAxes(axes, dataset=fig.dataset)
        fig.panels.append(wrapper)
        wrappers[id(axes)] = wrapper
        return wrapper

    def routed(pyplot_name: str, method: str, original: Any) -> Any:
        @functools.wraps(original)
        def call(*args: Any, **kwargs: Any) -> Any:
            if pyplot_name in ("xlim", "ylim") and not args and not kwargs:
                return original()
            target = current_axes()
            if target is None:
                _warn(f"plt.{pyplot_name}: drawing on a twinned Axes is not captured - it draws in the preview only")
                return original(*args, **kwargs)
            result = getattr(target, method)(*args, **kwargs)
            if pyplot_name == "scatter":
                # As pyplot.scatter does, so a bare plt.colorbar() finds it.
                _plt.sci(result)
            return result

        return call

    originals = {"subplots": _plt.subplots}
    _plt.subplots = patched_subplots
    for pyplot_name, method in _PYPLOT_ROUTES.items():
        originals[pyplot_name] = getattr(_plt, pyplot_name)
        setattr(_plt, pyplot_name, routed(pyplot_name, method, originals[pyplot_name]))
    try:
        yield captured
    finally:
        for pyplot_name, original in originals.items():
            setattr(_plt, pyplot_name, original)
        _warn_about_uncaptured_drawing(figures_before, wrappers)


def _warn_about_uncaptured_drawing(figures_before: set[int], wrappers: dict[int, CapturingAxes]) -> None:
    """Anything drawn, during a `capture()` block, on Axes that capture never
    saw - made by `fig.add_subplot`, `fig.add_axes`, `ax.twinx`, ... - is in
    no captured figure: say so, rather than leave it to be found missing."""

    for figure_number in _plt.get_fignums():
        if figure_number in figures_before:
            continue
        manager = _pylab_helpers.Gcf.get_fig_manager(figure_number)
        if manager is None:
            continue
        for axes in manager.canvas.figure.axes:
            if id(axes) in wrappers or getattr(axes, "_colorbar", None) is not None:
                continue
            if axes.lines or axes.collections or axes.patches or axes.images or axes.texts:
                _warn(
                    f"capture(): figure {figure_number} has Axes drawn on through calls capture() does not see "
                    "(fig.add_subplot, fig.add_axes, ax.twinx, ...) - they are in no captured figure"
                )
                break
