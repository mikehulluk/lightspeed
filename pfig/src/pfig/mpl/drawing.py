"""Drawing pfig's figures with matplotlib.

`draw` draws a figure package (one of its views, with its parameters'
values) on a matplotlib figure, and `preview_png` draws its preview; both
read through a `Source` (pfig.mpl.source). `render_figure_view` is the one
renderer under them, which a viewer drawing many figures calls with a
`Source` of its own. The artists' own pixels come from `pfig.mpl.artists`,
which capture's preview shares, so a captured figure's preview and the
figure drawn from its package are drawn by the same code.

Nothing here sets fonts process-wide: a figure's text is set in the
`FigureText` its `Source` gives.
"""

from __future__ import annotations

import calendar
import io
import logging
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Mapping, Sequence

import matplotlib
import matplotlib.dates as mdates
import numpy as np
import seriessource as ss
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PatchCollection
from matplotlib.figure import Figure as MatplotlibFigure
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import FixedFormatter, FixedLocator, FuncFormatter, LogLocator, MultipleLocator, NullFormatter

import pfig

from . import artists as panel_render
from .data import column_cells, column_coordinates
from .dates import format_date_axis, format_month_ordinal_axis
from .source import (
    CategoryAxis,
    CategoryError,
    Source,
    axis_label,
    axis_scale,
    figure_aspect,
    figure_width_px,
    table_view_header_styles,
)
from .source import to_float as _to_float
from .text import FigureText

logger = logging.getLogger(__name__)


@dataclass
class HoverPoint:
    axes: Any
    label: str
    x: Any
    y: Any
    x_categories: CategoryAxis | None
    y_categories: CategoryAxis | None
    # "day": a date; "utc": a UTC instant (the axis is in matplotlib date
    # numbers either way); None: a plain number.
    x_time: str | None


HOVER_PIXEL_THRESHOLD_SQ = 15.0**2


def format_hover_x(x_value: float, x_categories: CategoryAxis | None, x_time: str | None) -> str:
    category = x_categories.label(x_value) if x_categories is not None else None
    if category is not None:
        return category
    if x_time == "day":
        return mdates.num2date(x_value).strftime("%Y-%m-%d")
    if x_time == "utc":
        return mdates.num2date(x_value).strftime("%Y-%m-%d %H:%M:%S UTC")
    return f"{x_value:.4g}"


def render_figure_view(
    source: Source,
    fig: MatplotlibFigure,
    *,
    figure: str | None = None,
    view: str | None = None,
    parameter_values: dict[str, Any] | None = None,
    zoom_syncs: list[Any] | None = None,
    hover_sink: list[HoverPoint] | None = None,
) -> None:
    """Draws a figure of `source` on `fig`: one of its views, by id
    (`view`, in `source.views`), with the view's actions - pfig's
    `SetLimits` and `AddDecoration` - applied over it; or a figure as
    written, by id (`figure`, in `source.figures`). Give exactly one.

    `parameter_values` are the control parameters' values it is drawn
    with; by default, the source's current ones
    (`source.control_parameter_values`). A view fixes no parameter values:
    the values are the reader's, whichever view is drawn."""
    if (figure is None) == (view is None):
        raise TypeError("render_figure_view draws a figure= or a view=: give exactly one")
    fig.clear()
    # matplotlib holds an xlim callback by a weak reference, so a large
    # series' ZoomSync must be kept alive or it stops following the axes - in
    # particular a window set on a linked panel once every panel is drawn.
    # The caller keeps them past this call when it wants them (a viewer, to
    # pan and zoom); a static drawing keeps them for the drawing.
    if zoom_syncs is None:
        zoom_syncs = []

    text = source.figure_text()
    if view is None:
        figure_id, figure_view_actions = str(figure), ()
    else:
        found = source.views.get(view)
        if found is None:
            _draw_notice(fig, f"Unknown view: {view}", text)
            return
        figure_id, view_model = found
        figure_view_actions = view_model.actions

    package = source.figures.get(figure_id)
    if package is None:
        _draw_notice(fig, f"Unknown figure: {figure_id}", text)
        return
    model = package.figure

    if model.map is not None:
        axes = fig.add_subplot(111)
        _draw_map_contents(source, axes, figure_id, model.map)
        return

    specs = model.panels
    if not specs:
        raise TypeError(f"figure {figure_id!r} has no panels")
    panels = _add_panels(fig, specs)
    _share_x_axes(panels, specs)
    _share_y_axes(panels, specs)
    labels_x = _panels_labelling_x(panels, specs)
    # Panels sharing an x-axis share its tick labels, so they share its
    # categories too: a category has one place whichever panel draws it.
    x_categories_by_group: dict[Any, CategoryAxis | None] = {}
    for spec in specs:
        group = _x_share_group(spec)
        if group not in x_categories_by_group:
            x_categories_by_group[group] = CategoryAxis.for_axis(spec.x)

    for index, (axes, spec) in enumerate(zip(panels, specs)):
        _draw_plot_contents(
            source,
            axes,
            figure_id,
            spec,
            figure_view_actions=actions_for_panel(figure_view_actions, spec.id),
            parameter_values=parameter_values,
            zoom_syncs=zoom_syncs,
            show_title=index == 0,
            show_x_axis=index in labels_x,
            hover_sink=hover_sink,
            x_categories=x_categories_by_group[_x_share_group(spec)],
        )
    _reapply_x_windows(panels, specs, figure_view_actions)
    # Stacked panels' y labels sit at one x whatever width their tick labels
    # take, so the column reads as one. A placed panel is where its frame put it.
    fig.align_ylabels([axes for axes in panels if axes.get_subplotspec() is not None])


def _draw_notice(fig: MatplotlibFigure, message: str, text: FigureText) -> None:
    """Says, in the middle of `fig`, why nothing is drawn on it."""
    axes = fig.add_subplot(111)
    axes.text(0.5, 0.5, message, ha="center", va="center", fontproperties=text.body)
    axes.set_axis_off()


def _reapply_x_windows(
    panels: Sequence[Any], specs: Sequence[pfig.Panel], figure_view_actions: Sequence[pfig.Action]
) -> None:
    """Sets each panel's x window again, once every panel is drawn.

    A large series opens on the whole range of every series on its shared
    x-axis, so a panel drawn after the one a window was set on would undo
    it. Setting it again last makes it the window of the linked panels,
    and the series redraw for it.
    """
    for axes, spec in zip(panels, specs):
        x_window, _ = panel_windows(spec, actions_for_panel(figure_view_actions, spec.id))
        if x_window is not None:
            axes.set_xlim(*x_window)


def _add_panels(figure: MatplotlibFigure, specs: Sequence[pfig.Panel]) -> list[Any]:
    """One Axes per panel, placed as the panel asks.

    Panels without a `frame` are stacked top to bottom, each `height`
    tall relative to the others, and the figure's layout engine fits their
    margins to their labels. A panel with a `frame` is placed exactly there,
    as matplotlib's `add_axes` does, and the layout engine leaves it alone;
    when every panel is placed that way there is nothing for it to do.
    """
    panels: list[Any] = [None] * len(specs)
    stacked = [index for index, spec in enumerate(specs) if spec.frame is None]
    if stacked:
        ratios = [float(specs[index].height or 1.0) for index in stacked]
        grid = figure.add_gridspec(len(stacked), 1, height_ratios=ratios)
        for row, index in enumerate(stacked):
            panels[index] = figure.add_subplot(grid[row, 0])
    else:
        figure.set_layout_engine("none")
    for index, spec in enumerate(specs):
        frame = spec.frame
        if frame is not None:
            panels[index] = figure.add_axes((frame.left, frame.bottom, frame.width, frame.height))
    return panels


def _panels_labelling_x(panels: Sequence[Any], specs: Sequence[pfig.Panel]) -> set[int]:
    """Which panels label their x-axis: those with no panel of their share group below them.

    Panels sharing an x-axis read as one column, so only the lowest labels
    it; a panel sharing with nothing labels its own.
    """
    bottoms = [axes.get_position().y0 for axes in panels]
    groups = [_x_share_group(spec) for spec in specs]
    labelling: set[int] = set()
    for index, group in enumerate(groups):
        siblings = [other for other in range(len(panels)) if other != index and groups[other] == group]
        # Ungrouped panels are still linked together by _share_x_axes.
        if not any(bottoms[other] < bottoms[index] - 1e-9 for other in siblings):
            labelling.add(index)
    return labelling


def _x_share_group(spec: pfig.Panel) -> Any:
    """The group of panels whose x-axes are linked: the x axis's share group.

    Panels with no share group are linked to each other, except that a
    discrete x-axis links only with one of the same categories: linked
    panels share their tick labels, which would otherwise name one panel's
    categories under another's points.
    """
    group = spec.x.share_group
    if group is None and isinstance(spec.x, pfig.DiscreteAxis):
        return ("discrete", spec.x.categories)
    return group


def _share_x_axes(panels: Sequence[Any], specs: Sequence[pfig.Panel]) -> None:
    """Links the x-axes of panels whose x axes name the same share group.

    Panels with no share group are still linked to each other: a stack of
    panels reads as one figure. See _x_share_group.
    """
    leaders: dict[Any, Any] = {}
    for axes, spec in zip(panels, specs):
        group = _x_share_group(spec)
        leader = leaders.get(group)
        if leader is None:
            leaders[group] = axes
        else:
            axes.sharex(leader)


def _share_y_axes(panels: Sequence[Any], specs: Sequence[pfig.Panel]) -> None:
    """Links the y-axes of panels whose y axes name the same share group.

    Unlike x, a y-axis with no share group is linked to nothing: stacked
    panels usually plot different quantities, each on its own scale.
    """
    leaders: dict[Any, Any] = {}
    for axes, spec in zip(panels, specs):
        group = spec.y.share_group
        if group is None:
            continue
        leader = leaders.get(group)
        if leader is None:
            leaders[group] = axes
        else:
            axes.sharey(leader)


def _add_colorbar(axes: Any, mappable: Any) -> Any:
    """A colour bar to the right of `axes`.

    A stacked panel gives up some of its width for it, as matplotlib's
    `figure.colorbar(ax=...)` does. A panel placed by `frame` keeps its frame
    - the frame is where the author put the plot - and the bar goes just
    outside it, where `figure.colorbar` would have put it had the frame been
    the part of the panel left after the bar took its share; unless that is
    off the figure, when the bar takes its share of the frame after all.
    """
    if axes.get_subplotspec() is not None:
        return axes.figure.colorbar(mappable, ax=axes)
    # matplotlib's defaults: the bar's slot is `fraction` of the original
    # width, after a `pad` gap, and the plot keeps the rest.
    fraction, pad, aspect = 0.15, 0.05, 20
    left, bottom, width, height = axes.get_position().bounds
    original_width = width / (1.0 - fraction - pad)
    if left + original_width > 1.0:
        # No room beside a frame that reaches the figure's edge: the bar
        # takes its share of the frame instead.
        return axes.figure.colorbar(mappable, ax=axes)
    cax = axes.figure.add_axes((left + width + pad * original_width, bottom, fraction * original_width, height))
    cax.set_box_aspect(aspect)
    cax.set_anchor((0.0, 0.5))
    return axes.figure.colorbar(mappable, cax=cax)


def _draw_scatter_artist(
    axes: Any,
    artist: pfig.Scatter,
    series: Any,
    x_values: list[float],
    y_values: list[float],
    label: str,
    line_colors: dict[tuple[str, str], str],
    text: FigureText,
) -> None:
    style = {
        "marker": artist.marker,
        "alpha": artist.alpha,
        "edge_color": artist.edge_color,
        "edge_width": artist.edge_width,
    }
    default_size = artist.size or 24.0
    collection = None
    if series.color_kind == "continuous":
        collection = panel_render.draw_scatter(
            axes, x_values, y_values, label=label, size=series.sizes or default_size, color_values=series.colors, **style
        )
        if artist.colorbar is not False:
            colorbar = _add_colorbar(axes, collection)
            colorbar.set_label(series.color_label, fontproperties=text.axis_label, labelpad=text.axis_label_pad_pt)
            text.style_ticks(colorbar.ax)
    elif series.color_kind == "categorical":
        palette = matplotlib.colormaps["tab10"].colors
        categories = list(dict.fromkeys(series.colors))
        for category_index, category in enumerate(categories):
            indices = [index for index, value in enumerate(series.colors) if value == category]
            panel_render.draw_scatter(
                axes,
                [x_values[index] for index in indices],
                [y_values[index] for index in indices],
                label=str(category),
                size=[series.sizes[index] for index in indices] if series.sizes else default_size,
                color=palette[category_index % len(palette)],
                **style,
            )
    else:
        collection = panel_render.draw_scatter(
            axes, x_values, y_values, label=label, size=series.sizes or default_size,
            color=artist.color or line_colors.get((artist.data, artist.y)), **style
        )
    if collection is not None and artist.size_by is not None:
        handles, size_labels = collection.legend_elements(prop="sizes", num=4)
        size_legend = text.add_legend(axes, handles, size_labels, title=series.size_label, loc="lower right")
        axes.add_artist(size_legend)


def _not_drawn(axes: Any, figure_id: str, spec: pfig.Panel, message: str, text: FigureText) -> tuple[list[Any], list[str]]:
    """The panel left saying why it is not drawn."""
    logger.warning("Figure %r panel %r not drawn: %s", figure_id, spec.id, message)
    axes.text(0.5, 0.5, message, ha="center", va="center", wrap=True, fontproperties=text.body)
    axes.set_axis_off()
    return [], []


def _draw_plot_contents(
    source: Source,
    axes: Any,
    figure_id: str,
    spec: pfig.Panel,
    *,
    figure_view_actions: Sequence[pfig.Action] = (),
    parameter_values: dict[str, Any] | None = None,
    zoom_syncs: list[Any] | None = None,
    show_title: bool = True,
    show_x_axis: bool = True,
    hover_sink: list[HoverPoint] | None = None,
    x_categories: CategoryAxis | None = None,
) -> tuple[list[Any], list[str]]:
    """Draws one panel, with the view's actions on it (`figure_view_actions`).
    `x_categories` is the discrete x-axis's categories when the panel shares
    them with others; left out, a discrete x-axis gets its own."""
    active_parameter_values = source.control_parameter_values if parameter_values is None else parameter_values
    text = source.figure_text()
    x_axis, y_axis = spec.x, spec.y
    if axis_scale(x_axis) == "log":
        axes.set_xscale("log")
        _label_log_axis(axes.xaxis)
    if axis_scale(y_axis) == "log":
        axes.set_yscale("log")
        _label_log_axis(axes.yaxis)
    x_window, y_window = panel_windows(spec, figure_view_actions)
    has_data = False
    line_colors: dict[tuple[str, str], str] = {}
    # Shared by the axes' artists, so each category has one place on a discrete axis:
    if x_categories is None:
        x_categories = CategoryAxis.for_axis(x_axis)
    y_categories = CategoryAxis.for_axis(y_axis)
    visible_artists = [artist for artist in spec.artists if artist_visible(artist, active_parameter_values)]
    # Every artist's points before any is drawn, so a value outside a
    # discrete axis's categories leaves the panel saying so, not half drawn:
    try:
        all_series = [
            None if isinstance(artist, (pfig.TimeSeries, pfig.Image))
            else source.plot_series(artist, x_categories=x_categories, y_categories=y_categories)
            for artist in visible_artists
        ]
    except CategoryError as error:
        return _not_drawn(axes, figure_id, spec, str(error), text)
    for artist, series in zip(visible_artists, all_series):
        if isinstance(artist, pfig.Image):
            artist_start_time = source.timing.start()
            try:
                cells = _draw_image_artist(source, axes, artist, text)
            except (ss.Error, ValueError, KeyError) as error:
                return _not_drawn(axes, figure_id, spec, f"{column_ref(artist.data, artist.image)}: not drawn ({error})",
                                  text)
            source.timing.log(
                "plot.artist.build",
                artist_start_time,
                [("figure", figure_id), ("artist", column_ref(artist.data, artist.image)), ("kind", "image"),
                 ("points", cells)],
            )
            has_data = True
            continue
        if isinstance(artist, pfig.TimeSeries):
            artist_start_time = source.timing.start()
            try:
                zoom_sync = _install_timeseries_artist(source, axes, artist)
            except ss.NotDownloaded as error:
                # Not downloaded, and no pyramid to draw its overview from:
                # blanked, saying so; the remote-data bar downloads it.
                message = f"{artist.data}: not downloaded - Download it from the bar above ({error})"
                return _not_drawn(axes, figure_id, spec, message, text)
            if zoom_syncs is not None:
                zoom_syncs.append(zoom_sync)
            source.timing.log(
                "plot.envelope.build",
                artist_start_time,
                [
                    ("figure", figure_id),
                    ("artist", column_ref(artist.data, artist.y)),
                    ("kind", "timeSeries"),
                ],
            )
            has_data = True
            continue
        if not series.points:
            continue
        artist_start_time = source.timing.start()
        x_values = [x for x, _ in series.points]
        y_values = [y for _, y in series.points]
        if isinstance(artist, pfig.Scatter):
            label = artist.label or "_nolegend_"
            _draw_scatter_artist(axes, artist, series, x_values, y_values, label, line_colors, text)
            hover_label = label
        elif isinstance(artist, pfig.Stem):
            label = artist.label or "_nolegend_"
            panel_render.draw_stem(
                axes,
                x_values,
                y_values,
                label=label,
                color=artist.color,
                baseline=artist.baseline or 0.0,
                alpha=None,
            )
            hover_label = label
        else:
            fill = artist.fill
            line = panel_render.draw_line(
                axes,
                x_values,
                y_values,
                label=series.label,
                color=artist.color,
                linestyle=artist.line_style,
                linewidth=artist.line_width,
                draw_style=artist.draw_style,
                marker=artist.marker,
                alpha=artist.alpha,
                fill_color=None if fill is None else fill.color,
                fill_alpha=None if fill is None else fill.alpha,
                fill_baseline=(None if fill is None else fill.baseline) or 0.0,
            )
            line_colors[(artist.data, artist.y)] = line.get_color()
            hover_label = series.label
        if hover_sink is not None:
            hover_sink.append(
                HoverPoint(
                    axes=axes,
                    label=hover_label,
                    x=np.asarray(x_values, dtype=float),
                    y=np.asarray(y_values, dtype=float),
                    x_categories=x_categories,
                    y_categories=y_categories,
                    x_time=_hover_x_time(x_axis),
                )
            )
        source.timing.log(
            "plot.artist.build",
            artist_start_time,
            [
                ("figure", figure_id),
                ("artist", column_ref(artist.data, artist.y)),
                ("kind", artist.KIND),
                ("points", len(series.points)),
            ],
        )
        has_data = True

    if not has_data:
        axes.text(0.5, 0.5, "No plottable data", ha="center", va="center", fontproperties=text.body)
        axes.set_axis_off()
        return [], []

    # Every category gets a tick, a declared one too when nothing draws it,
    # and half a row's margin beyond the first and last. Panels sharing the
    # x-axis share its ticks, so the last panel drawn labels every category
    # its siblings numbered. The margin is data, not a limit, so an x window
    # set on any of the linked panels still wins:
    if x_categories is not None and x_categories.categories:
        # Not set_xticks, which would widen the view to every tick:
        axes.xaxis.set_major_locator(FixedLocator(range(len(x_categories.categories))))
        axes.xaxis.set_major_formatter(FixedFormatter(x_categories.categories))
        axes.update_datalim([(-0.5, 0.0), (len(x_categories.categories) - 0.5, 0.0)], updatey=False)
        axes.set_xmargin(0)
    if y_categories is not None and y_categories.categories:
        axes.set_yticks(range(len(y_categories.categories)), y_categories.categories)
        axes.set_ylim(-0.5, len(y_categories.categories) - 0.5)

    # Set on whichever panel it was given for: panels sharing the x-axis share
    # its limits, so it is the window of them all, not just of the panel that
    # labels the axis (fig.view().xlim() aims at the top one by default).
    if x_window is not None:
        axes.set_xlim(*x_window)
    if y_window is not None:
        axes.set_ylim(*y_window)
    # An axis said `inverted` runs the other way (set, not toggled, so a
    # shared axis drawn twice stays one way).
    if x_axis.inverted:
        axes.xaxis.set_inverted(True)
    if y_axis.inverted:
        axes.yaxis.set_inverted(True)

    _apply_decorations(axes, spec, panel_decorations(spec, figure_view_actions), text)
    text.set_ylabel(axes, axis_label(y_axis))
    axes.grid(True, color="#dddddd", linewidth=0.8)
    text.style_ticks(axes)
    # A panel titles itself when it says so; otherwise the figure's title
    # sits over the first panel, which is the whole title of a one-plot figure.
    if spec.title:
        text.set_title(axes, spec.title)
    elif show_title:
        text.set_title(axes, source.figures[figure_id].figure.title)
    if show_x_axis:
        text.set_xlabel(axes, axis_label(x_axis))
        _format_axis(axes, x_axis, "x")
    else:
        axes.tick_params(axis="x", labelbottom=False)
    handles, labels = _legend_entries(axes)
    if handles and spec.legend is not False:
        text.add_legend(axes, handles, labels, loc="best")
    return list(handles), list(labels)


def _legend_entries(axes: Any) -> tuple[list[Any], list[str]]:
    """The axes' legend entries, each kind of missing sample named once however many series hold it."""
    from lightspeed.mpl import MISSING_GID

    handles, labels = axes.get_legend_handles_labels()
    kept_handles: list[Any] = []
    kept_labels: list[str] = []
    seen_missing: set[str] = set()
    for handle, label in zip(handles, labels):
        if getattr(handle, "get_gid", lambda: None)() == MISSING_GID:
            if label in seen_missing:
                continue
            seen_missing.add(label)
        kept_handles.append(handle)
        kept_labels.append(label)
    return kept_handles, kept_labels


def _draw_map_contents(
    source: Source,
    axes: Any,
    figure_id: str,
    map_spec: pfig.Map,
) -> None:
    has_data = False
    text = source.figure_text()
    # The GeoJSON layers under the points, as the format draws them; a
    # labelled one is in the legend, first, by a patch of its colours.
    layer_handles = []
    for layer in map_spec.layers:
        handle = _draw_geojson_layer(source, axes, layer)
        if handle is not None:
            layer_handles.append(handle)
        has_data = True
    for points in map_spec.points:
        map_series = _map_scatter_points(source, points)
        if not map_series.points:
            continue
        _draw_map_scatter(axes, points, map_series, text)
        has_data = True

    if not has_data:
        axes.text(0.5, 0.5, "No plottable map data", ha="center", va="center", fontproperties=text.body)
        axes.set_axis_off()
        return

    limits = map_spec.limits
    if limits is not None:
        axes.set_xlim(float(limits.longitude_lower), float(limits.longitude_upper))
        axes.set_ylim(float(limits.latitude_lower), float(limits.latitude_upper))
    text.set_title(axes, source.figures[figure_id].figure.title)
    text.set_xlabel(axes, "Longitude")
    text.set_ylabel(axes, "Latitude")
    text.style_ticks(axes)
    axes.set_aspect("equal", adjustable="box")
    axes.grid(True, color="#dddddd", linewidth=0.6)
    handles, labels = axes.get_legend_handles_labels()
    handles = [*layer_handles, *handles]
    if handles:
        text.add_legend(axes, handles, [*(handle.get_label() for handle in layer_handles), *labels], loc="best")


def _draw_map_scatter(axes: Any, points: pfig.MapPoints, series: "MapScatterSeries", text: FigureText) -> None:
    longitudes = [longitude for longitude, _ in series.points]
    latitudes = [latitude for _, latitude in series.points]
    label = points.label or "_nolegend_"
    if series.color_kind == "continuous":
        collection = axes.scatter(
            longitudes,
            latitudes,
            label=label,
            s=series.sizes or 32.0,
            c=series.colors,
            cmap="viridis",
            edgecolors="white",
            linewidths=0.5,
            zorder=4,
        )
        colorbar = axes.figure.colorbar(collection, ax=axes)
        colorbar.set_label(series.color_label, fontproperties=text.axis_label, labelpad=text.axis_label_pad_pt)
        text.style_ticks(colorbar.ax)
    elif series.color_kind == "categorical":
        palette = matplotlib.colormaps["tab10"].colors
        categories = list(dict.fromkeys(series.colors))
        for category_index, category in enumerate(categories):
            indices = [index for index, value in enumerate(series.colors) if value == category]
            axes.scatter(
                [longitudes[index] for index in indices],
                [latitudes[index] for index in indices],
                label=str(category),
                s=[series.sizes[index] for index in indices] if series.sizes else 32.0,
                color=palette[category_index % len(palette)],
                edgecolors="white",
                linewidths=0.5,
                zorder=4,
            )
    else:
        axes.scatter(
            longitudes,
            latitudes,
            label=label,
            s=series.sizes or 32.0,
            edgecolors="white",
            linewidths=0.5,
            zorder=4,
        )


# A GeoJSON layer's look where it says none.
GEOJSON_FILL = "#eeeeee"
GEOJSON_STROKE = "#888888"
GEOJSON_ALPHA = 0.75
GEOJSON_LINE_WIDTH = 0.7


def _draw_geojson_layer(source: Source, axes: Any, layer: pfig.GeoJsonLayer) -> Patch | None:
    """Draw the layer's shapes; return, for a labelled layer with any, the
    legend's handle for it (matplotlib makes none for a PatchCollection)."""
    geojson = ss.read_json(source.read_text(layer.file), layer.file, null=True)
    patches = []
    for ring in _geojson_polygon_rings(geojson):
        if len(ring) >= 3:
            patches.append(Polygon(ring, closed=True))
    if not patches:
        return None
    look = {
        "facecolor": layer.fill or GEOJSON_FILL,
        "edgecolor": layer.stroke or GEOJSON_STROKE,
        "linewidth": GEOJSON_LINE_WIDTH,
        "alpha": layer.alpha if layer.alpha is not None else GEOJSON_ALPHA,
    }
    axes.add_collection(PatchCollection(patches, **look, zorder=1, label="_nolegend_"))
    axes.autoscale_view()
    return Patch(**look, label=layer.label) if layer.label else None


def _geojson_polygon_rings(geojson: dict[str, Any]) -> list[list[tuple[float, float]]]:
    rings: list[list[tuple[float, float]]] = []
    geojson_type = geojson["type"]
    if geojson_type == "FeatureCollection":
        for feature in geojson["features"]:
            rings.extend(_geojson_polygon_rings(feature["geometry"]))
        return rings
    if geojson_type == "Feature":
        return _geojson_polygon_rings(geojson["geometry"])
    if geojson_type == "Polygon":
        return [_geojson_ring_to_points(ring) for ring in geojson["coordinates"][:1]]
    if geojson_type == "MultiPolygon":
        for polygon in geojson["coordinates"]:
            rings.extend(_geojson_ring_to_points(ring) for ring in polygon[:1])
        return rings
    raise TypeError(f"Unsupported GeoJSON geometry type {geojson_type!r}")


def _geojson_ring_to_points(ring: Sequence[Sequence[Any]]) -> list[tuple[float, float]]:
    points = []
    for coordinate in ring:
        if len(coordinate) < 2:
            continue
        longitude = _to_float(coordinate[0])
        latitude = _to_float(coordinate[1])
        if longitude is not None and latitude is not None:
            points.append((longitude, latitude))
    return points


@dataclass(frozen=True)
class MapScatterSeries:
    points: list[tuple[float, float]]
    sizes: list[float] | None = None
    colors: list[Any] | None = None
    color_kind: str | None = None
    color_label: str | None = None



def _map_scatter_points(source: Source, points: pfig.MapPoints) -> MapScatterSeries:
    """A map's points, their columns read from one table of one dataset."""
    named = {field: column for field, column in (("longitude", points.longitude), ("latitude", points.latitude),
                                                 ("sizeBy", points.size_by), ("colorBy", points.color_by))
             if column is not None}
    columns = list(dict.fromkeys(named.values()))
    data = source.table(points.data, columns, what=f"map points of {points.data!r}: ")
    longitudes = column_coordinates(data.values[named["longitude"]])
    latitudes = column_coordinates(data.values[named["latitude"]])

    size_values: list[float | None] | None = None
    if "sizeBy" in named:
        size_values = column_coordinates(data.values[named["sizeBy"]])

    color_values: list[Any] | None = None
    color_kind: str | None = None
    color_label: str | None = None
    if "colorBy" in named:
        color_column = named["colorBy"]
        color_label = color_column
        if data.table.columns[color_column].dtype in ("integer", "natural", "double"):
            color_kind = "continuous"
            color_values = column_coordinates(data.values[color_column])
        else:
            color_kind = "categorical"
            color_values = [
                str(value) if value is not None else None
                for value in column_cells(data.values[color_column], data.table.columns[color_column])
            ]

    found = []
    sizes = [] if size_values is not None else None
    colors = [] if color_values is not None else None
    for index in range(data.rows):
        longitude = longitudes[index]
        latitude = latitudes[index]
        if longitude is not None and latitude is not None:
            found.append((longitude, latitude))
            if sizes is not None:
                sizes.append(size_values[index] or 32.0)
            if colors is not None:
                colors.append(color_values[index])
    return MapScatterSeries(points=found, sizes=sizes, colors=colors, color_kind=color_kind, color_label=color_label)


def column_ref(data: str, column: str) -> str:
    """A column of a dataset as logs and messages name it: `data['column']`."""
    return f"{data}['{column}']"


def actions_for_panel(actions: Sequence[pfig.Action], panel_id: str) -> tuple[pfig.Action, ...]:
    """The actions of a view that are on one panel."""
    return tuple(action for action in actions if action.panel == panel_id)


def panel_windows(
    spec: pfig.Panel, actions: Sequence[pfig.Action] = ()
) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """What a panel shows of x and y: its axes' limits, or the last a view
    sets (`actions`, on this panel), low to high; None where neither says,
    or the bounds are equal."""
    limits = {"x": getattr(spec.x, "limits", None), "y": getattr(spec.y, "limits", None)}
    for action in actions:
        if isinstance(action, pfig.SetLimits):
            limits[action.axis] = action.range
    return range_window(limits["x"], spec.x), range_window(limits["y"], spec.y)


def _range_bounds(range_: pfig.Range, axis: pfig.Axis) -> tuple[float | None, float | None]:
    """A range's bounds as coordinates of `axis`."""
    if isinstance(range_, pfig.NumberRange):
        return float(range_.lower), float(range_.upper)
    return _time_limit_coordinate(range_.start, axis), _time_limit_coordinate(range_.end, axis)


def range_window(range_: pfig.Range | None, axis: pfig.Axis) -> tuple[float, float] | None:
    """A range on `axis`, low to high; None for none, or a range of no width."""
    if range_ is None:
        return None
    lower, upper = _range_bounds(range_, axis)
    if lower is None or upper is None or lower == upper:
        return None
    return (min(lower, upper), max(lower, upper))


def _range_point(range_: pfig.Range, axis: pfig.Axis) -> float | None:
    """The one coordinate of a range whose bounds are equal (a span drawn as
    a line); None for a range with width."""
    lower, upper = _range_bounds(range_, axis)
    if lower is not None and lower == upper:
        return lower
    return None


def artist_visible(artist: pfig.Artist, parameter_values: dict[str, Any]) -> bool:
    """Whether an artist is drawn while the parameters have these values (its `visibleWhen`)."""
    condition = artist.visible_when
    return condition is None or parameter_values.get(condition.parameter) == condition.equals


def panel_decorations(spec: pfig.Panel, actions: Sequence[pfig.Action] = ()) -> tuple[pfig.Decoration, ...]:
    """A panel's decorations, then those a view adds to it, in order."""
    return (*spec.decorations, *(action.decoration for action in actions if isinstance(action, pfig.AddDecoration)))


def _apply_decorations(axes: Any, spec: pfig.Panel, decorations: Sequence[pfig.Decoration], text: FigureText) -> None:
    for decoration in decorations:
        if isinstance(decoration, pfig.Arrow):
            _apply_arrow_annotation(axes, decoration, text)
        elif isinstance(decoration, pfig.Rect):
            _apply_rect_decorator(axes, spec, decoration, text)
        elif isinstance(decoration, pfig.XSpan):
            _apply_span_decorator(axes, decoration, spec.x, panel_render.draw_vspan_decorator, text)
        else:
            _apply_span_decorator(axes, decoration, spec.y, panel_render.draw_hspan_decorator, text)


def _apply_span_decorator(axes: Any, span: pfig.XSpan | pfig.YSpan, axis: pfig.Axis, draw: Any, text: FigureText) -> None:
    """A band over a span's range, or a line where its bounds are equal."""
    point = _range_point(span.range, axis)
    if point is not None:
        draw(axes, (point, point), color=span.color, alpha=span.alpha, linewidth=span.line_width, label=span.label,
             label_font=text.annotation)
        return
    window = range_window(span.range, axis)
    if window is not None:
        draw(axes, window, color=span.color, alpha=span.alpha, label=span.label, label_font=text.annotation)


def _apply_rect_decorator(axes: Any, spec: pfig.Panel, rect: pfig.Rect, text: FigureText) -> None:
    """Shade the box between the rect's x and y ranges, without moving the axes.

    The box is added as a plain artist rather than a patch so that it does not
    take part in autoscaling: a decorator marks out a region of the data, and
    the data decides what the axes show, as with a span.
    """

    x_window = range_window(rect.x_range, spec.x)
    y_window = range_window(rect.y_range, spec.y)
    if x_window is None or y_window is None:
        return
    panel_render.draw_rect_decorator(
        axes,
        x_window,
        y_window,
        color=rect.color,
        alpha=rect.alpha,
        label=rect.label,
        label_font=text.annotation,
    )


def _apply_arrow_annotation(axes: Any, arrow: pfig.Arrow, text: FigureText) -> None:
    start = (float(arrow.start[0]), float(arrow.start[1]))
    end = (float(arrow.end[0]), float(arrow.end[1]))
    label = arrow.label or ""
    color = arrow.color or _DEFAULT_DECORATOR_COLOR
    if abs(start[0] - end[0]) < 1e-12 and abs(start[1] - end[1]) < 1e-12:
        axes.scatter(
            [end[0]],
            [end[1]],
            color=color,
            edgecolors="white",
            linewidths=0.8,
            s=46,
            zorder=5,
        )
        if label:
            axes.annotate(
                text=label,
                xy=end,
                xytext=tuple(arrow.label_offset) if arrow.label_offset is not None else (8.0, 8.0),
                textcoords="offset points",
                color=color,
                fontproperties=text.annotation,
                ha="left",
                va="center",
                annotation_clip=True,
            )
        return

    axes.annotate(
        text=label,
        xy=end,
        xytext=_arrow_label_position(start, end, arrow.label_at),
        textcoords="data",
        arrowprops={"arrowstyle": "->", "color": color, "linewidth": 1.8},
        color=color,
        fontproperties=text.annotation,
        ha="center",
        va="center",
        annotation_clip=True,
    )


def _format_axis(axes: Any, axis: pfig.Axis, orientation: str) -> None:
    if orientation == "x" and _axis_calendar(axis) == "month":
        _format_month_ordinal_axis(axes)
    if orientation == "x" and _axis_is_utc(axis):
        _format_matplotlib_date_axis(axes)


def _axis_is_utc(axis: pfig.Axis) -> bool:
    """A time axis whose coordinates are matplotlib date numbers.

    That is every time axis except a monthly one, which counts months: the
    UTC limits, a table's x on a clock or calendar (lightspeed.axis_x) and a
    date or datetime column (column_coordinates) all land in days since
    1970, as lightspeed's series do.
    """
    return isinstance(axis, pfig.TimeAxis) and axis.calendar != "month"


def _label_log_axis(axis: Any) -> None:
    """Label a log axis at 1, 2 and 5 times each power of ten, as plain numbers.

    Matplotlib's default labels only the powers themselves, as 10² and 10³,
    which leaves a five-fold rise with one label to read it by.
    """

    axis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 5.0)))
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,g}"))
    axis.set_minor_formatter(NullFormatter())


def _format_month_ordinal_axis(axes: Any) -> None:
    """A monthly calendar axis (months since January 1970): see date_axis."""
    format_month_ordinal_axis(axes.xaxis)
    axes.xaxis.set_minor_locator(MultipleLocator(1))
    axes.grid(True, which="minor", axis="x", color="#eeeeee", linewidth=0.45)


def _format_matplotlib_date_axis(axes: Any) -> None:
    """A UTC axis: as many ticks as fit, each labelled at its own resolution
    (the year, the month, the day, the time), with the larger unit said where
    it starts or changes rather than on every tick. See date_axis."""
    format_date_axis(axes.xaxis)
    axes.tick_params(axis="x", labelrotation=0)


def _hover_x_time(axis: pfig.Axis) -> str | None:
    if _axis_calendar(axis) == "day":
        return "day"
    if _axis_is_utc(axis):
        return "utc"
    return None


def _axis_calendar(axis: pfig.Axis) -> str | None:
    """A time axis's calendar ("day", "month"; None for instants, and for any other axis)."""
    if not isinstance(axis, pfig.TimeAxis) or axis.calendar == "instant":
        return None
    return axis.calendar


def _time_limit_coordinate(value: Any, axis: pfig.Axis) -> float | None:
    parsed = _parse_time_limit(value)
    if parsed is None:
        return None
    calendar_name = _axis_calendar(axis)
    if calendar_name == "day":
        return float(mdates.date2num(parsed.date()))
    if calendar_name == "month":
        # Months since January 1970, with the day as a fraction of its month.
        days_in_month = calendar.monthrange(parsed.year, parsed.month)[1]
        fraction = (parsed.day - 1 + (parsed.hour * 3600 + parsed.minute * 60 + parsed.second) / 86400) / days_in_month
        return float((parsed.year - 1970) * 12 + parsed.month - 1) + fraction
    return float(mdates.date2num(parsed))


def _parse_time_limit(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        try:
            return datetime.combine(date.fromisoformat(value), datetime.min.time())
        except ValueError:
            return None


def _draw_image_artist(source: Source, axes: Any, artist: pfig.Image, text: FigureText) -> int:
    """An image artist (pfig-format.md, 8.3), drawn by `panel_render.draw_image`,
    with its colour bar unless it says none. Returns its cell count."""
    drawn = panel_render.draw_image(
        axes, source.dataset(artist.data), artist.image, colormap=artist.colormap,
        vmin=artist.vmin, vmax=artist.vmax, scale=artist.scale,
        interpolation=artist.interpolation, aspect=artist.aspect, alpha=artist.alpha,
        missing_color=artist.missing_color,
    )
    if artist.colorbar is not False:
        colorbar = _add_colorbar(axes, drawn.mappable)
        if drawn.category_labels is not None:
            colorbar.set_ticks(range(len(drawn.category_labels)), labels=drawn.category_labels)
        colorbar.set_label(drawn.label if artist.color_label is None else artist.color_label,
                           fontproperties=text.axis_label, labelpad=text.axis_label_pad_pt)
        text.style_ticks(colorbar.ax)
    return drawn.cells


def _install_timeseries_artist(source: Source, axes: Any, artist: pfig.TimeSeries) -> Any:
    """A timeSeries artist: its column drawn by lightspeed (`plot_series`),
    which builds the pyramids it has none of in lightspeed's cache folder.
    Returns the `SeriesPlot`, which follows the zoom until closed."""
    import lightspeed.mpl

    dataset_id, column = artist.data, artist.y
    spec = source.datasets[dataset_id]
    report = source.cache_progress
    progress = (lambda done, total: report(dataset_id, column, done, total)) if report is not None else None
    options: dict[str, Any] = {}
    if artist.missing_marker == "none":
        options["show_missing"] = False
    try:
        return lightspeed.mpl.plot_series(
            axes,
            spec,
            column,
            target_buckets=artist.target_buckets,
            color=artist.color,
            fill_color=artist.fill_color,
            fill_alpha=artist.fill_alpha,
            indicator=source.debug_ui,
            indicator_font=source.figure_text().badge,
            timing=source.timing,
            progress=progress,
            **options,
        )
    except ss.NotDownloaded:
        raise
    except (ss.Error, lightspeed.InvalidSeriesError) as error:
        # Shown in the figure's place: say which dataset.
        raise ValueError(f"{dataset_id}: {error}") from error


_DEFAULT_DECORATOR_COLOR = "#1f5f73"


def _arrow_label_position(
    start: tuple[float, float],
    end: tuple[float, float],
    label_at: str | None,
) -> tuple[float, float]:
    """Where an arrow's label is: its start, or halfway along (`labelAt`)."""
    if label_at == "middle":
        return ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
    return start


# --- a figure of its own, its preview, and draw ----------------------------------

# The resolution a figure is laid out at: a point is 4/3 of a pixel, as on a
# web page, so figure text at its point size reads as a page's.
LAYOUT_DPI = 96.0
# The column a preview is drawn to, in layout pixels: A4's 180 mm.
PREVIEW_COLUMN_PX = 680
PREVIEW_DPI = 150


def new_figure(width: int, height: int, *, layout_dpi: float = LAYOUT_DPI) -> MatplotlibFigure:
    """A matplotlib figure of its own (no pyplot), `width` by `height` pixels at `layout_dpi`."""
    figure = MatplotlibFigure(
        figsize=(max(width, 1) / layout_dpi, max(height, 1) / layout_dpi),
        dpi=layout_dpi,
        constrained_layout=True,
    )
    FigureCanvasAgg(figure)
    return figure


def draw_table(source: Source, figure_id: str, width: int, *, layout_dpi: float = LAYOUT_DPI) -> MatplotlibFigure:
    """A table figure's first rows, with the cells a page sets, drawn as a
    matplotlib table on a figure of its own `width` pixels wide."""
    table_spec = source.figures[figure_id].figure.table
    preview = source.table_view_preview(table_spec)
    headers = preview.headers or preview.columns
    row_height_px = 22
    height = row_height_px * (len(preview.rows) + 1 + (1 if preview.truncated else 0)) + 8
    figure = MatplotlibFigure(figsize=(width / layout_dpi, height / layout_dpi), dpi=layout_dpi)
    FigureCanvasAgg(figure)
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    axes.set_axis_off()
    table = axes.table(
        cellText=preview.rows or [[""] * len(headers)],
        colLabels=headers,
        loc="upper center",
        cellLoc="left",
        colLoc="left",
        bbox=(0.0, 1.0 - row_height_px * (len(preview.rows) + 1) / height, 1.0, row_height_px * (len(preview.rows) + 1) / height),
    )
    table.auto_set_font_size(False)
    bold = "bold" in table_view_header_styles(table_spec)
    # Each column as wide as its longest text, in proportion.
    lengths = [
        max(len(str(text)) for text in [header, *(row[index] for row in preview.rows)]) + 2
        for index, header in enumerate(headers)
    ]
    # A character is about 0.62 of the font size wide; shrink the type until every column fits.
    fontsize = min(9.0, (width / layout_dpi * 72.0) / (0.62 * sum(lengths)))
    for (row, column), cell in table.get_celld().items():
        cell.set_width(lengths[column] / sum(lengths))
        cell.set_fontsize(fontsize)
        cell.set_edgecolor("#d1d5db")
        if row == 0:
            cell.set_facecolor("#f3f4f6")
            if bold:
                cell.get_text().set_fontweight("bold")
    if preview.truncated:
        axes.text(0.0, 0.0, f"Showing {len(preview.rows)} of {preview.total_rows} rows.", fontsize=8, va="bottom")
    return figure


def _source_of(package: Any, recordings: Any, files: Mapping[str, bytes] | None, text: FigureText | None) -> Source:
    """A Source of one package: a `pfig.FigurePackage` with its recordings,
    or a `pfig.OpenedPackage`, whose held recordings and files it adds."""
    found: dict[str, ss.RecordingSpec] = {}
    all_files: dict[str, bytes] = {}
    if isinstance(package, pfig.OpenedPackage):
        found.update(package.held)
        all_files.update(package.map_files)
        package = package.package
    if isinstance(recordings, Mapping):
        found.update(recordings)
    else:
        found.update({spec.id: spec for spec in recordings or ()})
    all_files.update(files or {})
    if not isinstance(package, pfig.FigurePackage):
        raise TypeError(f"draws a pfig.FigurePackage or pfig.OpenedPackage, not {type(package).__name__}")
    return Source({package.figure.id: package}, found, files=all_files, text=text)


def draw(
    package: pfig.FigurePackage | pfig.OpenedPackage,
    recordings: Mapping[str, ss.RecordingSpec] | Sequence[ss.RecordingSpec] = (),
    fig: MatplotlibFigure | None = None,
    *,
    view: str | None = None,
    parameters: Mapping[str, Any] | None = None,
    width: int = PREVIEW_COLUMN_PX,
    text: FigureText | None = None,
    files: Mapping[str, bytes] | None = None,
) -> MatplotlibFigure:
    """Draw a figure package's figure on `fig`, and return it.

    `package` is a `pfig.FigurePackage`, with the `recordings` it draws (by
    id, or a list), or a `pfig.OpenedPackage`, which brings its held
    recordings (give `recordings` for those it refers to). `view` is one of
    its views, by id: its limits and decorations are drawn too; with none,
    the figure as written. `parameters` set control parameters' values (each starts at
    its default). `text` is what its text is set in (`FigureText`),
    matplotlib's own by default; `files` the files its map layers draw, for
    a `FigurePackage`.

    With no `fig`, a figure of its own is made, `width` pixels across at
    `LAYOUT_DPI`, as tall as the figure's aspect says (a table, as its rows
    need).
    """
    source = _source_of(package, recordings, files, text)
    (figure_id, document), = source.figures.items()
    model = document.figure
    if view is not None and view not in source.views:
        raise KeyError(f"figure {figure_id!r} has no view {view!r}; it has "
                       f"{', '.join(repr(item.id) for item in document.views)}")
    values = dict(source.control_parameter_values)
    unknown = set(parameters or {}) - set(values)
    if unknown:
        raise KeyError(f"figure {figure_id!r} has no control parameter {sorted(unknown)[0]!r}")
    values.update(parameters or {})
    if model.table is not None:
        if fig is not None:
            raise ValueError(f"figure {figure_id!r} is a table, drawn on a figure of its own: give no fig")
        return draw_table(source, figure_id, figure_width_px(model, width, LAYOUT_DPI))
    if fig is None:
        pixels = figure_width_px(model, width, LAYOUT_DPI)
        fig = new_figure(pixels, int(pixels * figure_aspect(model)))
    zoom_syncs: list[Any] = []
    render_figure_view(source, fig, figure=figure_id if view is None else None, view=view,
                       parameter_values=values, zoom_syncs=zoom_syncs)
    # matplotlib holds a large series' zoom callbacks weakly: they live as long as the figure.
    fig._pfig_zoom_syncs = zoom_syncs  # type: ignore[attr-defined]
    return fig


@dataclass(frozen=True)
class Preview:
    """How a figure package's preview is drawn: to a column `column_px`
    layout pixels wide (a figure's `size` is of it), saved at `dpi`, its
    text set in `text` (`FigureText`, matplotlib's own when None), and
    stamped "DRAFT" when `draft`. The preview is never the deliverable:
    whatever shows the figure draws it from its document and data."""

    column_px: int = PREVIEW_COLUMN_PX
    dpi: int = PREVIEW_DPI
    text: FigureText | None = None
    draft: bool = False

    def __post_init__(self) -> None:
        if self.dpi <= 0:
            raise ValueError(f"a preview's dpi is more than zero, not {self.dpi}")
        if self.column_px <= 0:
            raise ValueError(f"a preview's column_px is more than zero, not {self.column_px}")


def preview_png(
    package: pfig.FigurePackage | pfig.OpenedPackage,
    recordings: Mapping[str, ss.RecordingSpec] | Sequence[ss.RecordingSpec] = (),
    *,
    preview: Preview | None = None,
    files: Mapping[str, bytes] | None = None,
) -> bytes:
    """A figure package's preview, as PNG bytes: its figure drawn as `draw`
    draws it (no view, every parameter at its default), as `preview` says.
    The same figure gives the same bytes: the PNG holds no matplotlib
    metadata."""
    preview = preview if preview is not None else Preview()
    figure = draw(package, recordings, width=preview.column_px, text=preview.text, files=files)
    if preview.draft:
        width = figure.get_figwidth() * LAYOUT_DPI
        figure.text(
            0.5, 0.5, "DRAFT",
            transform=figure.transFigure, ha="center", va="center", rotation=30,
            fontsize=max(12.0, width / LAYOUT_DPI * 72.0 / 6.0),
            fontweight="bold", color="#808080", alpha=0.3, zorder=1000,
        )
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=preview.dpi, metadata={"Software": None})
    return output.getvalue()


__all__ = [
    "LAYOUT_DPI", "HoverPoint", "Preview", "draw", "draw_table", "format_hover_x", "new_figure", "preview_png",
    "render_figure_view",
]
