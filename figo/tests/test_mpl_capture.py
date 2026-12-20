"""Ordinary matplotlib calls, captured as a figure package.

The preview a script draws and the figure a reader draws come from the same
calls, so these tests build a figure through `figo.mpl.subplots` or
`capture()`, write its package, and check what `figo.mpl.draw` draws from it.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from mpl_helpers import drawn

import figo
import figo.mpl
from figo.mpl import CapturingAxes, CapturingFigure


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _drawn(fig: CapturingFigure, tmp_path: Path) -> tuple[Figure, figo.Figure]:
    return drawn(fig, tmp_path)[:2]


def _added(fig) -> figo.Figure:
    return fig.configure(id="f", title="F").to_figure().figure


def test_a_two_panel_figure_round_trips_with_one_shared_x_column(tmp_path: Path) -> None:
    t = np.linspace(0.0, 1.0, 20)
    a, b = np.sin(t), np.cos(t)
    fig, (top, bottom) = figo.mpl.subplots(2, 1, sharex=True)
    top.plot(t, a, label="a", name="a", x_name="t")
    top.set_title("Top")
    bottom.scatter(t, b, label="b", name="b")
    bottom.set_yscale("log")

    # One column per array, however many panels plot it.
    assert list(fig.dataset.columns) == ["t", "a", "b"]

    figure, _ = _drawn(fig.configure(id="fig", title="Fig"), tmp_path)

    upper, lower = figure.axes
    [line] = upper.get_lines()
    assert np.allclose(line.get_ydata(), a)
    assert lower.get_yscale() == "log"
    assert lower in upper.get_shared_x_axes().get_siblings(upper)


def test_panels_with_different_lengths_get_a_dataset_per_length(tmp_path: Path) -> None:
    fig, (top, bottom) = figo.mpl.subplots(2, 1)
    top.plot(np.linspace(0.0, 1.0, 5), np.zeros(5))
    bottom.plot(np.linspace(0.0, 1.0, 9), np.ones(9))
    figure, _, parts = drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    assert [dataset.id for dataset in parts.datasets] == ["fig-data", "fig-data-n9"]
    assert len(figure.axes[1].get_lines()[0].get_xdata()) == 9


def test_panels_from_different_datasets_are_refused() -> None:
    with pytest.raises(ValueError, match="different CapturingDatasets"):
        CapturingFigure(Figure(), [CapturingAxes(Figure().add_subplot()),
                                   CapturingAxes(Figure().add_subplot())]).configure(id="fig", title="Fig").to_figure()


def test_a_grid_keeps_its_layout_in_the_drawing(tmp_path: Path) -> None:
    x = np.linspace(0.0, 1.0, 10)
    fig, grid = figo.mpl.subplots(2, 2, figsize=(8, 5))
    for axes in grid.flat:
        axes.plot(x, x)
    fig.configure(id="fig", title="Fig")
    figure, _ = _drawn(fig, tmp_path)
    assert all(panel.frame is not None for panel in fig.panels)
    figure.set_size_inches(8, 5)
    assert _positions(figure) == _positions(fig.mpl_figure)


def test_a_single_column_still_stacks() -> None:
    fig, (top, bottom) = figo.mpl.subplots(2, 1)
    top.plot([0.0, 1.0], [0.0, 1.0])
    bottom.plot([0.0, 1.0], [1.0, 0.0])
    _added(fig)
    assert [panel.frame for panel in fig.panels] == [None, None]


def test_a_grid_colour_bar_sits_beside_its_panel_as_in_the_preview(tmp_path: Path) -> None:
    x = np.linspace(0.0, 1.0, 10)
    fig, grid = figo.mpl.subplots(1, 2, figsize=(8, 3))
    grid[0].plot(x, x)
    points = grid[1].scatter(x, x, c=x)
    fig.colorbar(points, ax=grid[1], label="level")
    figure, _ = _drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    figure.set_size_inches(8, 3)
    assert _positions(figure) == _positions(fig.mpl_figure)
    assert figure.axes[-1].get_ylabel() == "level"


def test_calls_after_the_figure_is_built_draw_in_the_preview_only_and_warn(tmp_path: Path) -> None:
    fig, ax = figo.mpl.subplots()
    ax.plot([0.0, 1.0], [0.0, 1.0])
    parts = fig.configure(id="fig", title="Fig").to_figure()

    with pytest.warns(figo.mpl.CaptureWarning, match="already built"):
        ax.plot([0.0, 1.0], [5.0, 6.0])
    with pytest.warns(figo.mpl.CaptureWarning, match="already built"):
        ax.axvline(0.5)
    assert len(ax.mpl_axes.get_lines()) == 3  # the preview has all three

    [panel] = parts.figure.panels
    # The figure package has only the first line.
    assert len(panel.artists) == 1 and panel.decorations == ()


def test_figo_mpl_names_its_capture():
    assert figo.mpl.subplots is figo.mpl.capturing.subplots
    assert figo.mpl.CapturingFigure.write_figo


def test_fill_between_after_plot_becomes_that_lines_fill(tmp_path: Path) -> None:
    t = np.arange(5.0)
    y = np.array([1.0, 3.0, 2.0, 4.0, 1.0])
    fig, ax = figo.mpl.subplots()
    ax.plot(t, y, label="y", drawstyle="steps-post")
    ax.fill_between(t, y, 0.5, color="#336699", alpha=0.5)

    [artist] = ax.recorded_artists(figo.Line)
    assert artist.fill == figo.Fill(color="#336699", alpha=0.5, baseline=0.5)
    assert artist.draw_style == "stepsPost"
    # The preview's legend label moved onto the fill, as the app's does.
    [preview_fill] = ax.mpl_axes.collections
    assert preview_fill.get_label() == "y"

    figure, _ = _drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    [fill] = figure.axes[0].collections
    assert fill.get_label() == "y"


def test_fill_between_without_its_plot_is_drawn_in_the_preview_and_warns() -> None:
    _, ax = figo.mpl.subplots()
    with pytest.warns(figo.mpl.CaptureWarning, match="no plot"):
        ax.fill_between([0.0, 1.0], [1.0, 2.0])
    assert len(ax.mpl_axes.collections) == 1


def test_spans_and_lines_are_recorded_as_decorators(tmp_path: Path) -> None:
    fig, ax = figo.mpl.subplots()
    ax.plot([0.0, 1.0, 2.0], [0.0, 1.0, 0.5])
    ax.axvspan(0.2, 0.4, label="window")
    ax.axhline(0.75, color="#ff0000", label="limit")
    assert len(ax.actions) == 2

    figure, _ = _drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    texts = {text.get_text() for text in figure.axes[0].texts}
    assert {"window", "limit"} <= texts


def test_capture_wraps_plt_subplots_only_inside_the_block() -> None:
    with figo.mpl.capture() as figures:
        fig, ax = plt.subplots()
        ax.plot([0.0, 1.0], [1.0, 2.0])
        ax.bar([0.5], [1.0])  # not captured, but still drawn
    assert figures == [fig]
    assert len(ax.recorded_artists(figo.Line)) == 1
    assert len(ax.mpl_axes.patches) == 1
    _, plain = plt.subplots()
    assert not hasattr(plain, "mpl_axes")


# --- matplotlib's own call shapes ------------------------------------------


def test_plot_takes_format_strings_bare_y_and_several_lines(tmp_path: Path) -> None:
    t = np.linspace(0.0, 1.0, 5)
    fig, ax = figo.mpl.subplots()
    returned = ax.plot(t, t, "r--", t, t**2, "g^")
    ax.plot(t**3)
    assert isinstance(returned, list) and len(returned) == 2
    dashed, triangles, bare = ax.recorded_artists(figo.Line)
    assert (dashed.color, dashed.line_style, dashed.marker) == ("#ff0000", "--", None)
    assert (triangles.color, triangles.line_style, triangles.marker) == ("#008000", "none", "^")
    assert bare.x == "index"

    figure, _ = _drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    first = figure.axes[0].get_lines()[0]
    assert (first.get_linestyle(), first.get_color()) == ("--", "#ff0000")


def test_keyword_aliases_are_captured() -> None:
    _, ax = figo.mpl.subplots()
    ax.plot([0.0, 1.0], [1.0, 2.0], lw=3, ls=":", c="k", ds="steps-mid")
    [line] = ax.recorded_artists(figo.Line)
    assert (line.line_width, line.line_style, line.color, line.draw_style) == (3, ":", "#000000", "stepsMid")


def test_limits_take_every_matplotlib_form() -> None:
    _, ax = figo.mpl.subplots()
    ax.set_xlim((2.0, 3.0))
    assert ax.to_panel(id="p", data="d").x.limits == figo.NumberRange(lower=2.0, upper=3.0)
    ax.set_ylim(bottom=-1.0, top=4.0)
    ax.set_xlim(left=0.0)
    panel = ax.to_panel(id="p", data="d")
    # The last limits of an axis are the ones drawn.
    assert (panel.x.limits, panel.y.limits) == (figo.NumberRange(lower=0.0, upper=3.0),
                                                figo.NumberRange(lower=-1.0, upper=4.0))


def test_subplots_returns_matplotlibs_shape() -> None:
    _, grid = figo.mpl.subplots(2, 2)
    assert grid.shape == (2, 2)
    assert isinstance(grid[0, 1], CapturingAxes)
    assert all(isinstance(axes, CapturingAxes) for axes in grid.flat)
    _, column = figo.mpl.subplots(3, 1)
    assert column.shape == (3,)
    _, single = figo.mpl.subplots()
    assert isinstance(single, CapturingAxes)


# --- nothing changes the figure silently ------------------------------------


def test_uncapturable_keywords_reach_the_preview_and_warn() -> None:
    _, ax = figo.mpl.subplots()
    with pytest.warns(figo.mpl.CaptureWarning, match="zorder=9") as caught:
        [line] = ax.plot([0.0, 1.0], [1.0, 2.0], lw=5, zorder=9)
    assert line.get_zorder() == 9 and line.get_linewidth() == 5
    assert ax.recorded_artists(figo.Line)[0].line_width == 5
    # The warning points at this file, not at mpl_capture.
    assert caught[0].filename == __file__


def test_scatter_captures_alpha_size_and_per_point_colour(tmp_path: Path) -> None:
    x = np.linspace(0.0, 1.0, 6)
    y = x**2
    fig, ax = figo.mpl.subplots()
    ax.scatter(x, y, s=80, c=y, alpha=0.4, ec="k", lw=0.5, name="pts")
    [scatter] = ax.recorded_artists(figo.Scatter)
    assert (scatter.size, scatter.alpha, scatter.edge_color, scatter.edge_width) == (80.0, 0.4, "#000000", 0.5)
    # c is y itself, so it reuses y's column rather than copying it.
    assert scatter.color_by == scatter.y == "pts"

    figure, _ = _drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    [points] = [c for c in figure.axes[0].collections if len(c.get_offsets()) == 6]
    assert points.get_sizes()[0] == 80.0
    assert points.get_alpha() == pytest.approx(0.4)


def test_fidelity_losses_all_warn() -> None:
    _, ax = figo.mpl.subplots()
    with pytest.warns(figo.mpl.CaptureWarning, match="symlog"):
        ax.set_yscale("symlog")
    with pytest.warns(figo.mpl.CaptureWarning, match=r"marker='\$a\$'"):
        ax.plot([0.0, 1.0], [1.0, 2.0], linestyle="none", marker="$a$")
    # A markers-only line is never recorded as drawing nothing.
    assert ax.recorded_artists(figo.Line)[-1].marker == "o"
    with pytest.warns(figo.mpl.CaptureWarning, match="xmin=/xmax="):
        ax.axhline(0.5, 0.0, 0.5)
    with pytest.warns(figo.mpl.CaptureWarning, match="linestyle"):
        ax.axvline(0.5, linestyle="--")
    assert ax.y_scale == "linear"


def test_steps_mid_round_trips(tmp_path: Path) -> None:
    fig, ax = figo.mpl.subplots()
    ax.plot([0.0, 1.0, 2.0], [1.0, 3.0, 2.0], drawstyle="steps-mid")
    figure, _ = _drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    assert figure.axes[0].get_lines()[0].get_drawstyle() == "steps-mid"


def test_fill_between_on_a_y_two_lines_drew_is_not_guessed() -> None:
    t, y = np.arange(3.0), np.array([1.0, 2.0, 1.0])
    _, ax = figo.mpl.subplots()
    ax.plot(t, y, label="first")
    ax.plot(t, y, label="second")
    with pytest.warns(figo.mpl.CaptureWarning, match="ambiguous"):
        ax.fill_between(t, y, color="g")
    assert [line.fill for line in ax.recorded_artists(figo.Line)] == [None, None]


def test_fill_between_without_a_colour_captures_the_one_matplotlib_picked() -> None:
    t, y = np.arange(3.0), np.array([1.0, 2.0, 1.0])
    _, ax = figo.mpl.subplots()
    ax.plot(t, y)
    fill = ax.fill_between(t, y, alpha=0.3)
    assert ax.recorded_artists(figo.Line)[0].fill.color == to_hex(fill.get_facecolor()[0], keep_alpha=False)


# --- layout and data ---------------------------------------------------------


def _linked(figure: Figure, axis: str) -> bool:
    first, second = figure.axes
    siblings = (first.get_shared_x_axes() if axis == "x" else first.get_shared_y_axes()).get_siblings(first)
    return second in siblings


@pytest.mark.parametrize(
    ("sharex", "sharey", "x_linked", "y_linked"),
    [(False, False, False, False), (True, False, True, False), (False, True, False, True), ("all", "all", True, True)],
)
def test_shared_axes_link_in_the_app_as_in_matplotlib(tmp_path: Path, sharex, sharey, x_linked, y_linked) -> None:
    fig, (top, bottom) = figo.mpl.subplots(2, 1, sharex=sharex, sharey=sharey)
    top.plot([0.0, 1.0], [0.0, 1.0])
    bottom.plot([0.0, 2.0], [0.0, 5.0])
    figure, _ = _drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    assert (_linked(figure, "x"), _linked(figure, "y")) == (x_linked, y_linked)
    preview = fig.mpl_figure
    assert (_linked(preview, "x"), _linked(preview, "y")) == (x_linked, y_linked)


def test_height_ratios_become_panel_heights() -> None:
    fig, (top, bottom) = figo.mpl.subplots(2, 1, height_ratios=[3, 1])
    top.plot([0.0, 1.0], [0.0, 1.0])
    bottom.plot([0.0, 1.0], [1.0, 0.0])
    panels = [axes.to_panel(id=f"p{number}", data="d") for number, axes in enumerate(fig.panels)]
    assert [panel.height for panel in panels] == [3.0, 1.0]


def test_to_panel_defaults_to_the_dataset_id() -> None:
    fig, ax = figo.mpl.subplots()
    ax.plot([0.0, 1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="dataset id"):
        ax.to_panel(id="p")
    fig.configure(dataset_id="d")
    assert [artist.data for artist in ax.to_panel(id="p").artists] == ["d"]


# --- grids and colour bars ---------------------------------------------------


def _positions(figure: Figure) -> list[tuple[float, ...]]:
    figure.draw_without_rendering()
    return [tuple(round(float(value), 3) for value in axes.get_position().bounds) for axes in figure.axes]


def test_a_colour_bar_appears_only_when_the_script_made_one(tmp_path: Path) -> None:
    x = np.linspace(0.0, 1.0, 10)
    fig, ax = figo.mpl.subplots()
    ax.scatter(x, x, c=x)
    figure, _ = _drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    assert len(figure.axes) == 1


def test_a_framed_colour_bar_with_no_room_beside_its_frame_takes_a_share_of_it() -> None:
    from figo.mpl.drawing import _add_colorbar

    figure = Figure()
    axes = figure.add_axes((0.6, 0.1, 0.38, 0.8))
    colorbar = _add_colorbar(axes, axes.scatter([0, 1], [0, 1], c=[0, 1]))
    figure.draw_without_rendering()
    left, _, width, _ = colorbar.ax.get_position().bounds
    assert left + width <= 1.0


# --- dates, pyplot, legends, calls after add_to -------------------------------


def test_dates_on_x_make_a_time_axis_in_the_app(tmp_path: Path) -> None:
    import matplotlib.dates as mdates

    days = np.array(["2026-01-01", "2026-01-02", "2026-01-03"], dtype="datetime64[D]")
    fig, ax = figo.mpl.subplots()
    ax.plot(days, [1.0, 2.0, 3.0])
    ax.axvline(np.datetime64("2026-01-02"), label="mid")
    ax.set_xlim(np.datetime64("2025-12-31"), np.datetime64("2026-01-04"))
    figure, model = _drawn(fig.configure(id="fig", title="Fig"), tmp_path)

    [panel] = model.panels
    assert isinstance(panel.x, figo.TimeAxis)
    [line] = [line for line in figure.axes[0].get_lines() if line.get_linestyle() != ":"]
    assert np.allclose(line.get_xdata(), mdates.date2num(days))
    lower, upper = figure.axes[0].get_xlim()
    assert (lower, upper) == pytest.approx((mdates.date2num(np.datetime64("2025-12-31")), mdates.date2num(np.datetime64("2026-01-04"))))
    assert any(text.get_text() == "mid" for text in figure.axes[0].texts)


def test_pyplot_calls_inside_capture_are_recorded(tmp_path: Path) -> None:
    with figo.mpl.capture() as figures:
        plt.figure()
        top = plt.subplot(211)
        plt.plot([0.0, 1.0, 2.0], [1.0, 2.0, 0.5], "r-", label="a")
        plt.title("Top")
        plt.subplot(212, sharex=top)
        plt.scatter([0.0, 1.0, 2.0], [3.0, 1.0, 2.0])
        plt.xlim(0.0, 2.0)
    [fig] = figures
    assert [len(panel.recorded_artists(figo.Line)) for panel in fig.panels] == [1, 0]
    assert [len(panel.recorded_artists(figo.Scatter)) for panel in fig.panels] == [0, 1]
    assert fig.panels[0].title == "Top"

    figure, _ = _drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    upper, lower = figure.axes
    assert lower in upper.get_shared_x_axes().get_siblings(upper)
    assert upper.get_lines()[0].get_color() == "#ff0000"


def test_drawing_capture_cannot_see_warns_at_the_end_of_the_block() -> None:
    with pytest.warns(figo.mpl.CaptureWarning, match="in no captured figure"):
        with figo.mpl.capture():
            fig = plt.figure()
            fig.add_subplot().plot([0.0, 1.0], [1.0, 2.0])


def test_a_legend_carries_over_only_when_the_preview_has_one(tmp_path: Path) -> None:
    fig, (with_legend, without) = figo.mpl.subplots(2, 1)
    with_legend.plot([0.0, 1.0], [0.0, 1.0], label="shown")
    with_legend.legend()
    without.plot([0.0, 1.0], [1.0, 0.0], label="not shown")
    figure, _ = _drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    assert [axes.get_legend() is not None for axes in figure.axes] == [True, False]


def test_every_one_character_matplotlib_marker_is_captured_as_it_is(tmp_path: Path) -> None:
    import warnings

    fig, ax = figo.mpl.subplots()
    markers = [".", ",", "d", "X", "1", "|"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", figo.mpl.CaptureWarning)
        x = np.array([0.0, 1.0, 2.0])
        for offset, marker in enumerate(markers):
            ax.plot(x, np.array([offset, offset + 1.0, offset]), "k" + marker)
    assert [line.marker for line in ax.recorded_artists(figo.Line)] == markers
    figure, _ = _drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    assert [line.get_marker() for line in figure.axes[0].get_lines()][: len(markers)] == markers


def test_strings_on_an_axis_make_it_discrete(tmp_path: Path) -> None:
    fig, (by_region, by_event) = figo.mpl.subplots(2, 1)
    by_region.plot(["north", "south", "east"], [3.0, 1.0, 2.0], "o-")
    by_region.scatter(["west", "north"], [0.5, 2.5])
    times = np.array([1.0, 2.0, 3.0])
    by_event.scatter(times, ["start", "stop", "start"])
    figure, model = _drawn(fig.configure(id="fig", title="Fig"), tmp_path)

    assert model.panels[0].x.categories == ("north", "south", "east", "west")
    assert model.panels[1].y.categories == ("start", "stop")
    assert [tick.get_text() for tick in figure.axes[0].get_xticklabels()][:4] == ["north", "south", "east", "west"]


def test_stems_are_captured_with_their_colour_and_baseline(tmp_path: Path) -> None:
    fig, ax = figo.mpl.subplots()
    with pytest.warns(figo.mpl.CaptureWarning, match="baseline line"):
        ax.stem([0.0, 1.0, 2.0], [1.0, -1.0, 2.0], linefmt="C2-", bottom=0.5, label="taps")
    ax.stem(np.array([1.0, 3.0, 2.0]), basefmt=" ")
    [first, second] = ax.recorded_artists(figo.Stem)
    # The format string resolves C2 to its colour, which is what is stored.
    assert (first.color, first.baseline, first.label) == ("#2ca02c", 0.5, "taps")
    assert second.x == "index"

    figure, model = _drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    stems = [artist for artist in model.panels[0].artists if isinstance(artist, figo.Stem)]
    assert len(stems) == 2


# --- figsize ----------------------------------------------------------------


def test_figsize_becomes_the_figures_aspect(recwarn) -> None:
    fig, ax = figo.mpl.subplots(figsize=(10, 2))
    ax.plot([0.0, 1.0], [1.0, 3.0])
    assert _added(fig).size == figo.Size(aspect=0.2)
    assert not [warning for warning in recwarn if issubclass(warning.category, figo.mpl.CaptureWarning)]


def test_figsize_under_capture_becomes_the_aspect_too() -> None:
    with figo.mpl.capture() as figures:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot([0.0, 1.0], [1.0, 3.0])
    assert _added(figures[0]).size == figo.Size(aspect=0.75)


def test_a_size_given_to_configure_wins_over_figsize() -> None:


    fig, ax = figo.mpl.subplots(figsize=(10, 2))
    ax.plot([0.0, 1.0], [1.0, 3.0])
    fig.configure(size=figo.Size(aspect=0.5))
    assert _added(fig).size == figo.Size(aspect=0.5)


def test_no_figsize_leaves_the_size_unset() -> None:
    fig, ax = figo.mpl.subplots()
    ax.plot([0.0, 1.0], [1.0, 3.0])
    assert _added(fig).size is None
