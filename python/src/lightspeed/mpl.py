"""Drawing with matplotlib: `plot_series`, `SeriesPlot`, `plot_envelope` and friends.

Needs matplotlib (`pip install "lightspeed-series[mpl]"`). Everything here
draws a `lightspeed.view.Frame`; what to draw is decided by `RecordingView`
and `PiecewiseView`, so another plotting library can draw the same picture
without this module.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import seriessource as ss
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.text import Text

from .constants import DEFAULT_CHUNK_SIZE, PLOT_SERIES_HOOK
from .pieces import PiecewiseView, SeriesPiece
from .query import QueryResult
from .recording import RecordingView, axis_kind, choose_column, message_for
from .timing import TimingProbeLike
from .view import (
    DEFAULT_MISSING_MARKER,
    MISSING_MARK_COLOR,
    Frame,
    MissingStyle,
    kinds_present,
    missing_styles,
)

__all__ = [
    "INDICATOR_GID",
    "MARK_SHAPES",
    "MISSING_GID",
    "MissingMarks",
    "SeriesPlot",
    "add_indicator",
    "check_axis_kind",
    "plot_envelope",
    "plot_pieces",
    "plot_series",
    "series_x_union",
    "update_envelope_artists",
]

INDICATOR_GID = "lightspeed-envelope-indicator"
MISSING_GID = "lightspeed-missing"
DEFAULT_FILL_ALPHA = 1.0
MISSING_MARK_SIZE_PT = 5.0

# lightspeed.view's marker shapes, as matplotlib markers.
MARK_SHAPES = {"cross": "x", "circle": "o", "square": "s", "triangle": "^", "diamond": "D", "none": None}
# Zoomed out, a bucket holding a kind of missing sample gets a tick of that
# kind's colour along the foot of the axes, this far up (axes fraction).
RUG_Y = 0.0
RUG_MARKER_SIZE_PT = 6.0

_EMPTY = np.array([], dtype=np.float64)


class MissingMarks:
    """The marks for a series' missing samples, one pair of lines per kind of missing.

    Draws a frame's `marks` (zoomed in: each missing sample at the height of
    the last good one) and its `rug` (zoomed out: a tick along the foot of
    the axes for each bucket holding that kind).

    Lines are made for the kinds `kinds_present` names (a series' whole
    extent, which the first, zoomed-out query shows), so the legend - built
    once the figure is drawn - names every kind the series has.
    """

    def __init__(
        self,
        ax: Axes,
        *,
        kinds_present: list[int],
        styles: dict[int, MissingStyle] | None = None,
        enabled: bool = True,
    ) -> None:
        self.ax = ax
        self.enabled = enabled
        all_styles = missing_styles(styles)
        self.points: dict[int, Line2D] = {}
        self.rugs: dict[int, Line2D] = {}
        if not enabled:
            return
        for kind in kinds_present:
            style = all_styles.get(kind, MissingStyle())
            shape = MARK_SHAPES.get(style.marker, "x")
            if shape is None:
                continue
            filled = shape != "x"
            (points,) = ax.plot(
                [], [],
                linestyle="none",
                marker=shape,
                markersize=MISSING_MARK_SIZE_PT,
                markeredgewidth=1.0,
                color=style.color,
                markerfacecolor=style.color if filled else "none",
                label=style.label or "_nolegend_",
                zorder=4,
                gid=MISSING_GID,
            )
            (rug,) = ax.plot(
                [], [],
                linestyle="none",
                marker="|",
                markersize=RUG_MARKER_SIZE_PT,
                markeredgewidth=1.0,
                color=style.color,
                transform=ax.get_xaxis_transform(),
                label="_nolegend_",
                zorder=4,
                clip_on=False,
            )
            # Marks sit inside the axes; they must not move its layout (and an
            # empty, unclipped line would give tight_layout nonsense bounds).
            points.set_in_layout(False)
            rug.set_in_layout(False)
            self.points[kind] = points
            self.rugs[kind] = rug

    def update(self, frame: Frame | QueryResult) -> None:
        if isinstance(frame, QueryResult):
            frame = Frame.of(frame)
        for kind in self.points:
            mx, my = frame.marks.get(kind, (_EMPTY, _EMPTY))
            self.points[kind].set_data(mx, my)
            rug_x = frame.rug.get(kind, _EMPTY)
            self.rugs[kind].set_data(rug_x, np.full(rug_x.shape, RUG_Y))
            # Both stay visible, holding no data when not in use: a hidden
            # line would also hide its symbol in the legend.

    def get_visible(self) -> bool:
        """Whether anything is marked now."""
        return any(len(line.get_xdata()) for line in [*self.points.values(), *self.rugs.values()])


def plot_envelope(
    ax: Axes,
    result: QueryResult | Frame,
    *,
    color: str | None = None,
    fill_color: str | None = None,
    fill_alpha: float | None = None,
    line_kwargs: dict | None = None,
    fill_kwargs: dict | None = None,
    missing_marker: str = DEFAULT_MISSING_MARKER,
    missing_styles: dict[int, MissingStyle] | None = None,
    label: str | None = None,
) -> tuple[Line2D, Line2D, PolyCollection, MissingMarks]:
    """Draws a min/max envelope: two edge lines and the band between them,
    plus the marks for missing samples (see `MissingMarks`).

    `color` is the edge colour and, unless `fill_color` is given, the band
    colour too; the band is opaque unless `fill_alpha` says otherwise. With no
    colour given at all the series takes one step of the axes' colour cycle,
    so all three artists read as a single series rather than one colour per line.
    `label` names the series in a legend: one entry, on the min line, which
    is the one shown at every zoom.
    """
    frame = result if isinstance(result, Frame) else Frame.of(result)
    line_kwargs = dict(line_kwargs or {})
    fill_kwargs = dict(fill_kwargs or {})
    if color is None:
        color = line_kwargs.get("color") or ax._get_lines.get_next_color()
    line_kwargs["color"] = color
    fill_kwargs["color"] = fill_color if fill_color is not None else color
    if fill_alpha is not None:
        fill_kwargs["alpha"] = fill_alpha

    line_kwargs.setdefault("linewidth", 0.8)
    fill_kwargs.setdefault("alpha", DEFAULT_FILL_ALPHA)
    fill_kwargs.setdefault("linewidth", 0.0)

    line_label = line_kwargs.pop("label", None) if label is None else label
    line_kwargs.pop("label", None)
    fill_kwargs.pop("label", None)
    (line_min,) = ax.plot(frame.x, frame.y_min, label="_nolegend_" if line_label is None else line_label, **line_kwargs)
    (line_max,) = ax.plot(frame.x, frame.y_max, label="_nolegend_", **line_kwargs)
    fill = ax.fill_between(frame.x, frame.y_min, frame.y_max, label="_nolegend_", **fill_kwargs)
    marks = MissingMarks(
        ax, kinds_present=kinds_present(frame.result), styles=missing_styles, enabled=missing_marker != "none"
    )
    _apply_envelope_mode(line_max, fill, marks, frame)

    return line_min, line_max, fill, marks


def update_envelope_artists(
    line_min: Line2D,
    line_max: Line2D,
    fill: PolyCollection,
    result: QueryResult | Frame,
    marks: MissingMarks | None = None,
) -> None:
    frame = result if isinstance(result, Frame) else Frame.of(result)
    line_min.set_data(frame.x, frame.y_min)
    line_max.set_data(frame.x, frame.y_max)
    # fill is a FillBetweenPolyCollection; set_data() (not set_verts()) is required
    # so its cached _bbox used by get_datalim()/relim() is refreshed too.
    fill.set_data(frame.x, frame.y_min, frame.y_max)
    _apply_envelope_mode(line_max, fill, marks, frame)


def _apply_envelope_mode(line_max: Line2D, fill: PolyCollection, marks: MissingMarks | None, frame: Frame) -> None:
    """Show the envelope only when there is one.

    Once the frame is raw samples, y_min and y_max coincide, so the max line
    and the fill would just retrace the min line; hide them and let the min
    line stand as the plain data line.
    """
    line_max.set_visible(frame.envelope)
    fill.set_visible(frame.envelope)
    if marks is not None:
        marks.update(frame)


def add_indicator(ax: Axes, color: str, font: Any | None = None) -> Text:
    """Adds a small corner badge to the axes, stacked below any earlier badges.

    ``font`` is a matplotlib FontProperties; without one the badge is drawn
    at rcParams' "x-small".
    """
    existing = sum(1 for text in ax.texts if text.get_gid() == INDICATOR_GID)
    font_kwargs: dict[str, Any] = {"fontproperties": font} if font is not None else {"fontsize": "x-small"}
    return ax.text(
        0.99,
        0.98 - 0.08 * existing,
        "",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=color,
        **font_kwargs,
        gid=INDICATOR_GID,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": color, "alpha": 0.8},
        zorder=10,
    )




_SERIES_X_RANGE = "_lightspeed_series_x_range"
_AXIS_KIND = "_lightspeed_axis_kind"
_PLOTS = "_lightspeed_plots"


def series_x_union(ax: Axes, x_start: float, x_end: float) -> tuple[float, float]:
    """Record a series' x extent on `ax`, and return the extent of every series
    on `ax` and on the axes sharing its x: the range the axes should open on."""
    own = getattr(ax, _SERIES_X_RANGE, None)
    if own is not None:
        x_start, x_end = min(own[0], x_start), max(own[1], x_end)
    setattr(ax, _SERIES_X_RANGE, (x_start, x_end))
    for sibling in ax.get_shared_x_axes().get_siblings(ax):
        other = getattr(sibling, _SERIES_X_RANGE, None)
        if other is not None:
            x_start, x_end = min(other[0], x_start), max(other[1], x_end)
    return x_start, x_end


def check_axis_kind(ax: Axes, kind: str) -> None:
    """ValueError if `ax`, or Axes sharing its x, shows another kind of x
    (`lightspeed.axis_kind`) than `kind`."""
    for sibling in ax.get_shared_x_axes().get_siblings(ax):
        shown = getattr(sibling, _AXIS_KIND, None)
        if shown is not None and shown != kind:
            raise ValueError(f"these Axes show {shown} x; this series' x is {kind}, which cannot share them")


def _claim_axis_kind(ax: Axes, kind: str) -> None:
    """Records `kind` as what `ax` shows; a date axis gets date ticks."""
    check_axis_kind(ax, kind)
    if getattr(ax, _AXIS_KIND, None) is None:
        setattr(ax, _AXIS_KIND, kind)
        if kind in ("utc", "dates"):
            import matplotlib.dates as mdates

            locator = mdates.AutoDateLocator(tz="UTC")
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz="UTC"))


class SeriesPlot:
    """A series drawn on an Axes, kept in step with its zoom.

    `view` is what it draws from (a `RecordingView`, or a `PiecewiseView`),
    `lines` the envelope's (min, max) edge lines (zoomed in to raw samples
    the min line is the data line and the max line is hidden), `fill` the
    band between them, `badge` the corner badge (a matplotlib `Text`, or
    None) and `message` what went wrong, or None.

    The Axes keeps the plot alive, so a plot not kept still follows the
    zoom. It is closed by `close()`, a `with`, or its figure closing, never
    by garbage collection; after that its artists stay as last drawn, and
    its view is closed. A `SourceChangedError` or `SourceMissingError` while
    redrawing blanks the series, puts what will fix it in its badge, closes
    it, and is raised into matplotlib's callback handler.
    """

    def __init__(
        self,
        ax: Axes,
        view: RecordingView | PiecewiseView,
        *,
        kind: str | None = None,
        label: str | None = None,
        color: str | None = None,
        fill_color: str | None = None,
        fill_alpha: float | None = None,
        missing_marker: str = DEFAULT_MISSING_MARKER,
        missing_styles: dict[int, MissingStyle] | None = None,
        indicator: bool = True,
        indicator_font: Any | None = None,
        on_query: Callable[[QueryResult], None] | None = None,
        timing: TimingProbeLike | None = None,
    ) -> None:
        if getattr(ax, PLOT_SERIES_HOOK, None) is not None:
            raise TypeError(f"{type(ax).__name__} draws large series itself: plot this one with "
                            "lightspeed.plot_series(ax, spec, ...), which hands it over")
        if kind is not None:
            _claim_axis_kind(ax, kind)
        self.ax = ax
        self.view = view
        self.on_query = on_query
        self.timing = timing
        self.badge: Text | None = None
        self.message: str | None = None
        self.closed = False
        self._indicator_font = indicator_font

        # The axes open on every series they show - this one, and any already
        # on them or on axes sharing their x - not on this series alone. A
        # column with no rows leaves the range alone.
        extent = view.full_x_range()
        if extent is not None:
            x_start, x_end = series_x_union(ax, *extent)
            # Setting the limits notifies every series already on these axes,
            # and every panel sharing them, which redraw for the wider range.
            ax.set_xlim(x_start, x_end)
        frame = view.frame(*ax.get_xlim(), self._width_px(), force=True)
        self._line_min, self._line_max, self._fill, self._marks = plot_envelope(
            ax, frame, color=color, fill_color=fill_color, fill_alpha=fill_alpha, missing_marker=missing_marker,
            missing_styles=missing_styles, label=label)
        if indicator:
            self.badge = add_indicator(ax, self._line_min.get_color(), indicator_font)
            self.badge.set_text(frame.label)
        ax.relim()
        ax.autoscale_view(scalex=False, scaley=True)
        if on_query is not None:
            on_query(frame.result)

        plots = getattr(ax, _PLOTS, None)
        if plots is None:
            plots = []
            setattr(ax, _PLOTS, plots)
        plots.append(self)  # the Axes keeps the plot alive
        self._xlim_cid = ax.callbacks.connect("xlim_changed", self._on_xlim_changed)
        self._canvas = ax.figure.canvas
        self._close_cid = self._canvas.mpl_connect("close_event", self._on_figure_closed)

    @property
    def lines(self) -> tuple[Line2D, Line2D]:
        return self._line_min, self._line_max

    @property
    def fill(self) -> PolyCollection:
        return self._fill

    def _width_px(self) -> float | None:
        try:
            return float(self.ax.get_window_extent().width)
        except Exception:
            return None

    def _on_xlim_changed(self, ax: Axes) -> None:
        if self.closed:
            return
        x_start, x_end = ax.get_xlim()
        redraw_start = self.timing.start() if self.timing is not None else None
        try:
            frame = self.view.frame(x_start, x_end, self._width_px())
        except (ss.SourceChangedError, ss.SourceMissingError) as error:
            self._failed(error)
            raise
        if frame is None:
            # Already showing exactly this. Another series installing itself
            # on these axes, or a panel sharing them, sets the limits we are at.
            return
        update_envelope_artists(self._line_min, self._line_max, self._fill, frame, self._marks)
        if self.badge is not None:
            self.badge.set_text(frame.label)
        ax.relim()
        ax.autoscale_view(scalex=False, scaley=True)
        if self.on_query is not None:
            self.on_query(frame.result)
        ax.figure.canvas.draw_idle()
        if self.timing is not None and redraw_start is not None:
            self.timing.log("lightspeed.redraw", redraw_start,
                            (("x_start", x_start), ("x_end", x_end), ("level", frame.result.level),
                             ("points", int(frame.x.shape[0]))))

    def _failed(self, error: BaseException) -> None:
        """Blanks the series and says in its badge what will fix it."""
        empty = Frame.of(QueryResult(x=np.array([]), y_min=np.array([]), y_max=np.array([]), level=-1,
                                     from_cache=False, missing=np.array([], dtype=np.uint32)))
        update_envelope_artists(self._line_min, self._line_max, self._fill, empty, self._marks)
        self.message = message_for(error)
        if self.badge is None:
            self.badge = add_indicator(self.ax, MISSING_MARK_COLOR, self._indicator_font)
        self.badge.set_text(self.message)
        self.badge.set_color(MISSING_MARK_COLOR)
        self.badge.get_bbox_patch().set_edgecolor(MISSING_MARK_COLOR)
        self.close()
        self.ax.figure.canvas.draw_idle()

    def _on_figure_closed(self, event: Any) -> None:
        self.close()

    def close(self) -> None:
        """Stops following the zoom and closes the view; the artists stay."""
        if self.closed:
            return
        self.closed = True
        self.ax.callbacks.disconnect(self._xlim_cid)
        self._canvas.mpl_disconnect(self._close_cid)
        plots = getattr(self.ax, _PLOTS, [])
        if self in plots:
            plots.remove(self)
        close = getattr(self.view, "close", None)
        if close is not None:
            close()

    def __enter__(self) -> "SeriesPlot":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def plot_series(
    ax: Any,
    spec: ss.RecordingSpec,
    column: str | None = None,
    *,
    label: str | None = None,
    color: str | None = None,
    fill_color: str | None = None,
    fill_alpha: float | None = None,
    target_buckets: int | None = None,
    missing_marker: str = DEFAULT_MISSING_MARKER,
    missing_styles: dict[int, MissingStyle] | None = None,
    indicator: bool = True,
    indicator_font: Any | None = None,
    cache_dir: Any = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    timing: TimingProbeLike | None = None,
    progress: Callable[[int, int], None] | None = None,
    on_query: Callable[[QueryResult], None] | None = None,
) -> Any:
    """Plots `column` of the recording `spec` on `ax`, kept in step with its
    zoom, and returns the `SeriesPlot`.

    Builds the pyramid of each part that has none (`cache_dir`, `chunk_size`;
    `progress(done, total)` counts their rows) and raises what a build
    raises. `column` may be left out when the spec has one column that is
    not an index column. Status codes are drawn as the spec says;
    `missing_styles` maps a status code to a `MissingStyle` to draw it
    otherwise. `target_buckets` caps the buckets across the axes. `label`
    names the series in a legend.

    An `ax` that defines `__lightspeed_plot_series__`
    (`lightspeed.PLOT_SERIES_HOOK`) draws the series itself: it is called as
    `hook(spec, column=column, **options)`, with every option above, and
    what it returns is returned.
    """
    options = dict(
        label=label, color=color, fill_color=fill_color, fill_alpha=fill_alpha, target_buckets=target_buckets,
        missing_marker=missing_marker, missing_styles=missing_styles, indicator=indicator,
        indicator_font=indicator_font, cache_dir=cache_dir, chunk_size=chunk_size, timing=timing,
        progress=progress, on_query=on_query,
    )
    hook = getattr(ax, PLOT_SERIES_HOOK, None)
    if hook is not None:
        return hook(spec, column=column, **options)
    if not isinstance(spec, ss.RecordingSpec):
        raise TypeError(f"lightspeed plots a seriessource RecordingSpec, not {type(spec).__name__}")
    column = choose_column(spec, column)
    kind = axis_kind(spec.table_of(column).index)
    check_axis_kind(ax, kind)  # before anything is built
    view = RecordingView(spec, column, cache_dir=cache_dir, chunk_size=chunk_size, target_buckets=target_buckets,
                         progress=progress, timing=timing)
    try:
        return SeriesPlot(
            ax, view, kind=kind, label=label, color=color, fill_color=fill_color, fill_alpha=fill_alpha,
            missing_marker=missing_marker, missing_styles=view.missing_styles(missing_styles), indicator=indicator,
            indicator_font=indicator_font, on_query=on_query, timing=timing)
    except BaseException:
        view.close()
        raise


def plot_pieces(
    ax: Axes,
    pieces: Sequence[SeriesPiece],
    *,
    target_buckets: int | None = None,
    gap_over: float | None = None,
    timing: TimingProbeLike | None = None,
    **options: Any,
) -> SeriesPlot:
    """Plots several pieces as one series, with one set of artists and one
    zoom handler. `missing_styles` here is by kind (mask bit); the other
    options are `SeriesPlot`'s. An `ax` that draws large series itself (see
    `plot_series`) takes a recording only, so it raises TypeError."""
    view = PiecewiseView(pieces, target_buckets=target_buckets, timing=timing, gap_over=gap_over)
    return SeriesPlot(ax, view, timing=timing, **options)
