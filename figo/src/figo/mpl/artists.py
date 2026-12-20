"""Pure matplotlib drawing for Panel artists and decorators.

This is the one place a line's draw style, fill, and decorator shapes are
defined. `drawing.py` calls it to draw a package's figures; `capturing.py`
calls it to draw a panel straight out of a script that is building one,
before that panel is ever written to a package. Both end up drawing the
same pixels from the same code.

Nothing here knows about a `Source`, loaded packages, or the builders'
dataclasses - it only takes plain arrays and plain keyword styling, the
common ground between "an artist read from a package" and "an artist
object a script just built".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from matplotlib.patches import Rectangle

# A UTC axis is drawn in matplotlib date numbers: days since 1970-01-01 UTC.
NS_PER_DAY = 86_400 * 1_000_000_000

# A line artist's drawStyle, as matplotlib's drawstyle names it.
MPL_DRAW_STYLES = {"straight": "default", "stepsPre": "steps-pre", "stepsPost": "steps-post", "stepsMid": "steps-mid"}

# A filled line artist's drawStyle, as matplotlib's fill_between `step` names it.
MPL_FILL_STEPS: dict[str, str | None] = {"straight": None, "stepsPre": "pre", "stepsPost": "post", "stepsMid": "mid"}

DEFAULT_RECT_COLOR = "#f3d36b"
DEFAULT_RECT_ALPHA = 0.35
DEFAULT_DECORATOR_COLOR = "#1f5f73"
DEFAULT_SCATTER_EDGE_COLOR = "white"
DEFAULT_SCATTER_EDGE_WIDTH = 0.45
# figo's default for a line and a span alike, in points.
DEFAULT_LINE_WIDTH = 1.5


def draw_line(
    axes: Any,
    x_values: Sequence[float],
    y_values: Sequence[Any],
    *,
    label: str | None = None,
    color: str | None = None,
    linestyle: str | None = None,
    linewidth: float | None = None,
    draw_style: str | None = None,
    marker: str | None = None,
    alpha: float | None = None,
    fill_color: str | None = None,
    fill_alpha: float | None = None,
    fill_baseline: float = 0.0,
) -> Any:
    # A legend takes its handle from whichever artist carries the label. A
    # thin or zero-width line (the usual case once it's filled, for a
    # histogram-style look) makes a near-invisible swatch, so the label goes
    # on the fill instead when there is one - the legend then shows the
    # actual filled color, not a sliver of the line underneath it.
    (line,) = axes.plot(
        x_values,
        y_values,
        label=None if fill_color else label,
        color=color,
        linestyle=linestyle or "-",
        marker=marker,
        linewidth=DEFAULT_LINE_WIDTH if linewidth is None else linewidth,
        drawstyle=MPL_DRAW_STYLES[draw_style or "straight"],
        alpha=1.0 if alpha is None else alpha,
    )
    if fill_color:
        y_fill = np.array([np.nan if y is None else y for y in y_values], dtype=float)
        axes.fill_between(
            x_values,
            fill_baseline,
            y_fill,
            step=MPL_FILL_STEPS[draw_style or "straight"],
            color=fill_color,
            alpha=1.0 if fill_alpha is None else fill_alpha,
            linewidth=0,
            label=label,
        )
    return line


def draw_scatter(
    axes: Any,
    x_values: Sequence[float],
    y_values: Sequence[float],
    *,
    label: str | None = None,
    color: str | None = None,
    marker: str | None = None,
    alpha: float | None = None,
    size: float | Sequence[float] = 24.0,
    edge_color: str | None = None,
    edge_width: float | None = None,
    color_values: Sequence[float] | None = None,
) -> Any:
    # `color_values`, given, colours each point from the viridis colormap,
    # as a continuous colorBy column does.
    colour_kwargs: dict[str, Any] = {"c": color_values, "cmap": "viridis"} if color_values is not None else {"color": color}
    return axes.scatter(
        x_values,
        y_values,
        label=label,
        s=size,
        **colour_kwargs,
        marker=marker or "o",
        edgecolors=DEFAULT_SCATTER_EDGE_COLOR if edge_color is None else edge_color,
        linewidths=DEFAULT_SCATTER_EDGE_WIDTH if edge_width is None else edge_width,
        alpha=1.0 if alpha is None else alpha,
        zorder=3,
    )


def draw_stem(
    axes: Any,
    x_values: Sequence[float],
    y_values: Sequence[float],
    *,
    label: str | None = None,
    color: str | None = None,
    baseline: float = 0.0,
    alpha: float | None = None,
) -> tuple[Any, Any]:
    markerline, stemlines, _ = axes.stem(x_values, y_values, bottom=baseline, basefmt=" ")
    markerline.set_label(label)
    markerline.set_alpha(1.0 if alpha is None else alpha)
    stemlines.set_alpha(1.0 if alpha is None else alpha)
    if color:
        markerline.set_color(color)
        stemlines.set_color(color)
    return markerline, stemlines


def draw_hspan_decorator(
    axes: Any,
    y_window: tuple[float, float],
    *,
    color: str | None = None,
    alpha: float | None = None,
    linewidth: float | None = None,
    label: str | None = None,
    label_font: Any = None,
) -> Any:
    """Like `draw_vspan_decorator`, but a horizontal line/band at a y value
    or range instead of a vertical one at an x value/range."""

    lower, upper = y_window
    text_kwargs = {"fontproperties": label_font} if label_font is not None else {}
    if lower == upper:
        line_color = color or DEFAULT_DECORATOR_COLOR
        artist = axes.axhline(
            lower,
            color=line_color,
            linestyle=":",
            linewidth=DEFAULT_LINE_WIDTH if linewidth is None else linewidth,
            alpha=0.95 if alpha is None else alpha,
        )
        if label:
            axes.text(
                0.98,
                lower,
                label,
                ha="right",
                va="bottom",
                transform=axes.get_yaxis_transform(),
                color=line_color,
                **text_kwargs,
            )
        return artist
    artist = axes.axhspan(lower, upper, color=color or DEFAULT_RECT_COLOR, alpha=DEFAULT_RECT_ALPHA if alpha is None else alpha)
    if label:
        axes.text(
            0.96,
            sum(y_window) / 2,
            label,
            ha="right",
            va="center",
            transform=axes.get_yaxis_transform(),
            **text_kwargs,
        )
    return artist


def draw_rect_decorator(
    axes: Any,
    x_window: tuple[float, float],
    y_window: tuple[float, float],
    *,
    color: str | None = None,
    alpha: float | None = None,
    label: str | None = None,
    label_font: Any = None,
) -> Any:
    box = Rectangle(
        (x_window[0], y_window[0]),
        x_window[1] - x_window[0],
        y_window[1] - y_window[0],
        facecolor=color or DEFAULT_RECT_COLOR,
        edgecolor=color or DEFAULT_RECT_COLOR,
        alpha=DEFAULT_RECT_ALPHA if alpha is None else alpha,
        linewidth=1.2,
        # Under the data lines, as a VSpan is.
        zorder=1,
    )
    axes.add_artist(box)
    if label:
        text_kwargs = {"fontproperties": label_font} if label_font is not None else {}
        axes.text(
            (x_window[0] + x_window[1]) / 2,
            y_window[1],
            label,
            ha="center",
            va="bottom",
            color=DEFAULT_DECORATOR_COLOR,
            clip_on=True,
            **text_kwargs,
        )
    return box


def draw_vspan_decorator(
    axes: Any,
    x_window: tuple[float, float],
    *,
    color: str | None = None,
    alpha: float | None = None,
    linewidth: float | None = None,
    label: str | None = None,
    label_font: Any = None,
) -> Any:
    """`x_window` of equal bounds draws a single vertical marker line; unequal
    bounds shade the span between them. Returns the line or the shaded patch."""

    lower, upper = x_window
    text_kwargs = {"fontproperties": label_font} if label_font is not None else {}
    if lower == upper:
        line_color = color or DEFAULT_DECORATOR_COLOR
        artist = axes.axvline(
            lower,
            color=line_color,
            linestyle=":",
            linewidth=DEFAULT_LINE_WIDTH if linewidth is None else linewidth,
            alpha=0.95 if alpha is None else alpha,
        )
        if label:
            axes.text(
                lower,
                0.98,
                label,
                ha="right",
                va="top",
                rotation=90,
                transform=axes.get_xaxis_transform(),
                color=line_color,
                **text_kwargs,
            )
        return artist
    artist = axes.axvspan(lower, upper, color=color or DEFAULT_RECT_COLOR, alpha=DEFAULT_RECT_ALPHA if alpha is None else alpha)
    if label:
        axes.text(
            sum(x_window) / 2,
            0.96,
            label,
            ha="center",
            va="top",
            transform=axes.get_xaxis_transform(),
            **text_kwargs,
        )
    return artist


# --- images -------------------------------------------------------------------

@dataclass(frozen=True)
class DrawnImage:
    """An image drawn: its matplotlib artist (for a colour bar), the colour
    bar's default label (the image's label, or name, and unit), its category
    labels in colour order for a category image, and its cell count."""

    mappable: Any
    label: str
    category_labels: list[str] | None
    cells: int


def image_edges(axis: Any) -> np.ndarray:
    """An image axis's cell edges as a panel places them: numbers as they
    are, moments as matplotlib date numbers (days since 1970 UTC)."""
    edges = axis.edges()
    if edges.dtype.kind == "M":
        return edges.astype("datetime64[ns]").view(np.int64) / NS_PER_DAY
    return np.asarray(edges, dtype=np.float64)


def _evenly_spaced(edges: np.ndarray) -> bool:
    steps = np.diff(edges)
    return bool(len(steps)) and bool(np.allclose(steps, steps[0], rtol=1e-9, atol=0.0))


def draw_image(
    axes: Any,
    spec: Any,
    name: str,
    *,
    colormap: str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    scale: str | None = None,
    interpolation: str | None = None,
    aspect: str | None = None,
    alpha: float | None = None,
    missing_color: str | None = None,
) -> DrawnImage:
    """Image `name` of recording `spec` on `axes` (figo-format.md, 8.3): its
    columns across x and its rows up y, each cell where the image's
    coordinates put it. Evenly spaced cells are drawn as one picture
    (`imshow`, over the extent their edges give); others cell by cell
    (`pcolormesh`). Missing cells, and values <= 0 on a log scale, are
    `missing_color`, transparent when unset."""
    import matplotlib
    from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, Normalize

    with spec.open() as recording:
        reader = recording.images[name]
        image = reader.image
        values = np.asarray(reader.read())
        x_edges = image_edges(reader.column_axis)
        y_edges = image_edges(reader.row_axis)
    category_labels: list[str] | None = None
    if image.categories is not None:
        # One colour a category, in their order: the cell holds its code.
        codes = list(image.categories)
        lookup = {code: index for index, code in enumerate(codes)}
        values = np.vectorize(lambda code: lookup[int(code)], otypes=[float])(values)
        palette = matplotlib.colormaps[colormap or "tab10"].colors
        cmap = ListedColormap(palette[: len(codes)])
        norm: Any = BoundaryNorm(np.arange(len(codes) + 1) - 0.5, len(codes))
        category_labels = [str(label) for label in image.categories.values()]
    else:
        values = values.astype(np.float64)
        cmap = matplotlib.colormaps[colormap or "viridis"].copy()
        norm = LogNorm(vmin=vmin, vmax=vmax) if scale == "log" else Normalize(vmin=vmin, vmax=vmax)
    cmap = cmap.copy()
    cmap.set_bad(missing_color or (0.0, 0.0, 0.0, 0.0))
    if _evenly_spaced(x_edges) and _evenly_spaced(y_edges):
        # imshow's extent runs left to right and bottom to top: cells whose
        # coordinates step down are turned round to match.
        if x_edges[-1] < x_edges[0]:
            values, x_edges = values[:, ::-1], x_edges[::-1]
        if y_edges[-1] < y_edges[0]:
            values, y_edges = values[::-1, :], y_edges[::-1]
        mappable = axes.imshow(
            values, cmap=cmap, norm=norm, alpha=alpha, origin="lower", aspect="auto",
            extent=(x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]),
            interpolation="antialiased" if interpolation == "auto" else "nearest",
        )
    else:
        mappable = axes.pcolormesh(x_edges, y_edges, np.ma.masked_invalid(values), cmap=cmap, norm=norm,
                                   alpha=alpha, shading="flat")
    if aspect == "equal":
        axes.set_aspect("equal", adjustable="box")
    label = image.label or image.name
    if image.unit:
        label = f"{label} ({image.unit})"
    return DrawnImage(mappable=mappable, label=label, category_labels=category_labels, cells=int(values.size))
