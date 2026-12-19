"""The document's rules, each refusal (pfig-format.md, sections 1 to 12)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from conftest import document, loads, package, panel, refused

import pfig

D = "d"
HELD = [pfig.HeldDataset(id=D, data_sha256="0" * 64)]
C, T, X = pfig.ContinuousAxis, pfig.TimeAxis, pfig.DiscreteAxis
N = pfig.NumberRange
TIMES = pfig.TimeRange(start="2026-01-01T00:00:00Z", end="2026-01-02T00:00:00Z")


def bad(value: pfig.FigurePackage, path: str, text: str = "") -> None:
    with pytest.raises(pfig.FormatError) as caught:
        pfig.dumps(value)
    assert caught.value.path == path, str(caught.value)
    assert text in caught.value.text, str(caught.value)


def good(value: pfig.FigurePackage) -> None:
    assert pfig.loads(pfig.dumps(value)) == value


def line(**fields) -> pfig.Line:
    return pfig.Line(**{"data": D, "y": "v", **fields})


A0 = "figure.panels[0].artists[0]"


# --- ids ------------------------------------------------------------------------------------


@pytest.mark.parametrize("value, path", [
    (package(panel(), datasets=HELD * 2), "datasets[1].id"),
    (package(panel(), panel()), "figure.panels[1].id"),
    (package(panel(), views=[pfig.View(id="v"), pfig.View(id="v")]), "views[1].id"),
])
def test_ids_are_unique_among_their_sort(value, path):
    bad(value, path, "there is a")


def test_ids_of_different_sorts_may_be_equal():
    good(package(panel(line(), id=D), datasets=HELD, views=[pfig.View(id=D)]))


@pytest.mark.parametrize("value", ["", "-a", ".a", "a b", "a/b", "é", "a:b"])
def test_an_id_follows_seriessource_rule(value):
    bad(package(panel(id=value)), "figure.panels[0].id", "must be an id")


@pytest.mark.parametrize("value", ["a", "A1", "rig-2", "a.b_c-d", "0"])
def test_ids_that_follow_the_rule(value):
    good(package(panel(id=value)))


# --- the figure -------------------------------------------------------------------------------


def test_a_figure_is_panels_a_table_or_a_map():
    bad(package(), "figure", "panels (one or more), a table or a map, and has none of them")
    good(package(table=pfig.Table(data=D), datasets=HELD))
    good(package(map=pfig.Map(points=[pfig.MapPoints(data=D, longitude="lon", latitude="lat")]), datasets=HELD))
    bad(package(panel(), table=pfig.Table(data=D), datasets=HELD), "figure", "not panels and table")
    bad(package(table=pfig.Table(data=D), map=pfig.Map(layers=[pfig.GeoJsonLayer(file="maps/a.geojson")]),
                datasets=HELD), "figure", "not table and map")


def test_a_title_is_not_empty():
    value = pfig.FigurePackage(figure=pfig.Figure(id="f", title="", panels=[panel()]), views=[pfig.View(id="f")])
    bad(value, "figure.title", "not empty")


@pytest.mark.parametrize("size, path, said", [
    (pfig.Size(width=pfig.Percent(value=0)), "figure.size.width.value", "greater than 0"),
    (pfig.Size(width=pfig.Percent(value=100.5)), "figure.size.width.value", "at most 100"),
    (pfig.Size(width=pfig.Millimetres(value=-1)), "figure.size.width.value", "greater than 0"),
    (pfig.Size(aspect=0), "figure.size.aspect", "greater than 0"),
    (pfig.Size(width=pfig.Share(value=1)), "figure.size.width", "must be an object of kind 'mm' or 'percent'"),
])
def test_figure_size(size, path, said):
    value = pfig.FigurePackage(figure=pfig.Figure(id="f", title="T", size=size, panels=[panel()]),
                               views=[pfig.View(id="f")])
    bad(value, path, said)


def test_a_percent_width_of_100_and_a_size_of_neither():
    for size in (pfig.Size(width=pfig.Percent(value=100)), pfig.Size()):
        good(pfig.FigurePackage(figure=pfig.Figure(id="f", title="T", size=size, panels=[panel()]),
                                views=[pfig.View(id="f")]))


# --- panels -------------------------------------------------------------------------------------


def test_height_is_refused_with_frame():
    frame = pfig.Frame(left=0, bottom=0, width=1, height=1)
    bad(package(panel(height=2, frame=frame)), "figure.panels[0].height", "refused with frame")
    good(package(panel(frame=frame), panel(id="q", height=2)))


@pytest.mark.parametrize("frame, path, said", [
    (dict(left=0.5, bottom=0, width=0.6, height=1), "figure.panels[0].frame.width", "past the figure's right"),
    (dict(left=0, bottom=0.5, width=1, height=0.6), "figure.panels[0].frame.height", "past the figure's top"),
    (dict(left=0, bottom=0, width=0, height=1), "figure.panels[0].frame.width", "greater than 0"),
    (dict(left=-0.1, bottom=0, width=0.5, height=1), "figure.panels[0].frame.left", "within 0..1"),
    (dict(left=0, bottom=1.5, width=0.5, height=1), "figure.panels[0].frame.bottom", "within 0..1"),
])
def test_a_frame_lies_within_the_figure(frame, path, said):
    bad(package(panel(frame=pfig.Frame(**frame))), path, said)


def test_a_frame_may_reach_the_edges_with_rounding():
    good(package(panel(frame=pfig.Frame(left=0.1, bottom=0.7, width=0.9, height=0.3))))


def test_height_is_positive():
    bad(package(panel(height=0)), "figure.panels[0].height", "greater than 0")


# --- axes --------------------------------------------------------------------------------------


@pytest.mark.parametrize("axis, path, said", [
    (C(limits=N(lower=2, upper=1)), "x.limits", "greater than upper"),
    (T(limits=pfig.TimeRange(start="2026-01-02T00:00:00Z", end="2026-01-01T00:00:00Z")), "x.limits", "after end"),
    (C(scale="log", limits=N(lower=0, upper=1)), "x.limits", "log axis"),
    (C(scale="Log"), "x.scale", "not one of 'linear', 'log'"),
    (T(calendar="CalendarDay"), "x.calendar", "not one of"),
    (X(categories=[]), "x.categories", "not empty"),
    (X(categories=["a", "a"]), "x.categories", "without repeats"),
    (X(categories=[""]), "x.categories[0]", "not empty"),
    (C(limits=TIMES), "x.limits", "must be an object of kind 'number'"),
    (T(limits=N(lower=0, upper=1)), "x.limits", "must be an object of kind 'time'"),
    (C(share_group="a b"), "x.shareGroup", "must be an id"),
])
def test_axis_rules(axis, path, said):
    bad(package(panel(x=axis)), f"figure.panels[0].{path}", said)


def test_a_discrete_axis_has_no_limits():
    doc = document("04-parameters.spec.json")
    doc["figure"]["panels"][0]["x"] = {"kind": "discrete", "limits": {"kind": "number", "lower": 0, "upper": 1}}
    refused(doc, "figure.panels[0].x.limits", "is not a field of a 'discrete'")


def test_continuous_only_has_unit_and_scale():
    doc = document("01-time-series.spec.json")
    doc["figure"]["panels"][0]["x"]["unit"] = "s"
    refused(doc, "figure.panels[0].x.unit", "is not a field of a 'time'")


@pytest.mark.parametrize("start, end", [
    ("2026-12-18T09:00:00Z", "2026-12-18T09:00:00.000000001Z"),
    ("2026-12-18T10:00:00+01:00", "2026-12-18T09:00:00Z"),
    ("2026-12-18T09:00:00.5-00:30", "2026-12-18T09:30:00.5Z"),
])
def test_times_in_any_offset(start, end):
    good(package(panel(x=T(limits=pfig.TimeRange(start=start, end=end)))))


@pytest.mark.parametrize("text", ["2026-12-18T09:00:00", "2026-12-18 09:00:00Z", "2026-12-18T09:00:00.0000000001Z",
                                  "2026-02-30T00:00:00Z", "2026-12-18T24:00:00Z", "2026-12-18T09:00:00+24:00",
                                  "2026-12-18", "26-12-18T09:00:00Z"])
def test_a_time_with_no_zone_or_out_of_range_is_refused(text):
    value = package(panel(x=T(limits=pfig.TimeRange(start=text, end="2027-01-01T00:00:00Z"))))
    bad(value, "figure.panels[0].x.limits.start", "must be a time")


def test_share_groups_are_one_kind_of_axis():
    bad(package(panel(x=C(share_group="g")), panel(id="q", x=T(share_group="g"))), "figure.panels[1].x",
        "shareGroup 'g'")
    bad(package(panel(x=C(share_group="g", unit="s")), panel(id="q", x=C(share_group="g", unit="ms"))),
        "figure.panels[1].x")
    bad(package(panel(y=C(share_group="g", scale="log")), panel(id="q", y=C(share_group="g"))), "figure.panels[1].y")
    bad(package(panel(y=C(share_group="g")), panel(id="q", y=C(share_group="g", inverted=True))),
        "figure.panels[1].y")
    # The default said or not is the same.
    good(package(panel(x=C(share_group="g", scale="linear", label="a", limits=N(lower=0, upper=1))),
                 panel(id="q", x=C(share_group="g", label="b"))))
    good(package(panel(x=T(calendar="instant")), panel(id="q", x=T())))


def test_x_axes_without_a_group_are_linked_and_so_one_kind():
    bad(package(panel(x=C()), panel(id="q", x=T())), "figure.panels[1].x", "no shareGroup")
    good(package(panel(x=C(share_group="own")), panel(id="q", x=T())))
    good(package(panel(y=C()), panel(id="q", y=T())))      # y axes are linked to nothing


# --- artists ---------------------------------------------------------------------------------------


def test_an_artist_draws_a_listed_dataset():
    bad(package(panel(pfig.Line(data="other", y="v")), datasets=HELD), f"{A0}.data", "not one of the package's")


@pytest.mark.parametrize("artist, path, said", [
    (line(line_style="none"), "lineStyle", "draw nothing"),
    (line(line_style="dotted"), "lineStyle", "not one of"),
    (line(line_width=0), "lineWidth", "greater than 0"),
    (line(alpha=1.5), "alpha", "within 0..1"),
    (line(color="C0"), "color", "must be a colour"),
    (line(color="0.5"), "color", "must be a colour"),
    (line(marker="O"), "marker", "not one of"),
    (line(draw_style="steps"), "drawStyle", "not one of"),
    (line(missing_marker="circle"), "missingMarker", "not one of 'cross', 'none'"),
    (line(fill=pfig.Fill(color="red", alpha=-0.1)), "fill.alpha", "within 0..1"),
    (line(fill=pfig.Fill(color="nope")), "fill.color", "must be a colour"),
    (line(y=""), "y", "not empty"),
    (pfig.Scatter(data=D, y="v", color="red", color_by="c"), "color", "refused with colorBy"),
    (pfig.Scatter(data=D, y="v", size=3, size_by="c"), "size", "refused with sizeBy"),
    (pfig.Scatter(data=D, y="v", size=0), "size", "greater than 0"),
    (pfig.Scatter(data=D, y="v", edge_width=-1), "edgeWidth", "0 or more"),
    (pfig.Scatter(data=D, y="v", edge_color="#12345"), "edgeColor", "must be a colour"),
    (pfig.Scatter(data=D, y="v", colorbar=True), "colorbar", "only with colorBy"),
    (pfig.Scatter(data=D, y="v", color_label="L"), "colorLabel", "needs colorBy"),
    (pfig.Scatter(data=D, y="v", color_by="c", colorbar=False, color_label="L"), "colorLabel", "colorbar true"),
    (pfig.TimeSeries(data=D, y="v", target_buckets=0), "targetBuckets", "1 or more"),
    (pfig.TimeSeries(data=D, y="v", fill_alpha=2), "fillAlpha", "within 0..1"),
    (pfig.TimeSeries(data=D, y="v", fill_color="clear"), "fillColor", "must be a colour"),
    (pfig.Stem(data=D, y="v", baseline="0"), "baseline", "must be a number"),
    (pfig.Image(data=D, image="i", colormap="jet"), "colormap", "not one of"),
    (pfig.Image(data=D, image="i", colormap="Viridis"), "colormap", "not one of"),
    (pfig.Image(data=D, image="i", vmin=1, vmax=1), "vmin", "less than vmax"),
    (pfig.Image(data=D, image="i", scale="log"), "vmin", "a log scale needs vmin"),
    (pfig.Image(data=D, image="i", scale="log", vmin=0), "vmin", "greater than 0"),
    (pfig.Image(data=D, image="i", colorbar=False, color_label="L"), "colorLabel", "colorbar is false"),
    (pfig.Image(data=D, image="i", interpolation="bilinear"), "interpolation", "not one of 'nearest', 'auto'"),
    (pfig.Image(data=D, image="i", aspect="square"), "aspect", "not one of 'auto', 'equal'"),
    (pfig.Image(data=D, image="i", missing_color="transparent"), "missingColor", "must be a colour"),
    (pfig.Image(data=D, image="i", alpha=-1), "alpha", "within 0..1"),
])
def test_artist_rules(artist, path, said):
    bad(package(panel(artist), datasets=HELD), f"{A0}.{path}", said)


@pytest.mark.parametrize("artist", [
    line(line_style="none", marker="|"), line(color="#ABCDEF"), line(color="DarkOrange"), line(color="#11223344"),
    pfig.Scatter(data=D, y="v", color_by="c", color_label="C"), pfig.Scatter(data=D, y="v", edge_width=0),
    pfig.Image(data=D, image="i", colormap="twilight_r", scale="log", vmin=1e-3),
    pfig.Image(data=D, image="i", colormap="tab20"), pfig.Image(data=D, image="i", vmax=3),
])
def test_artists_that_follow_the_rules(artist):
    good(package(panel(artist), datasets=HELD))


@pytest.mark.parametrize("artist, x, y", [
    (pfig.Stem(data=D, y="v"), C(), X()),
    (pfig.TimeSeries(data=D, y="v"), X(), C()),
    (pfig.TimeSeries(data=D, y="v"), T(), X()),
    (pfig.Image(data=D, image="i"), X(), C()),
    (pfig.Image(data=D, image="i"), C(), X()),
])
def test_which_artists_may_use_a_discrete_axis(artist, x, y):
    bad(package(panel(artist, x=x, y=y), datasets=HELD), A0, "cannot use a discrete")


def test_line_and_scatter_may_use_discrete_axes_and_stem_a_discrete_x():
    good(package(panel(line(), pfig.Scatter(data=D, y="v"), x=X(), y=X()), datasets=HELD))
    good(package(panel(pfig.Stem(data=D, y="v"), x=X()), datasets=HELD))


def test_text_is_unicode():
    bad(package(panel(line(label="\ud800")), datasets=HELD), f"{A0}.label", "lone surrogate")
    good(package(panel(line(label="Δt ≥ 0 $x$\nsecond line")), datasets=HELD))


def test_numbers_are_python_numbers():
    bad(package(panel(height=float("nan"))), "figure.panels[0].height", "not a finite number")
    bad(package(panel(legend=1)), "figure.panels[0].legend", "true or false")


@pytest.mark.parametrize("value, python", [
    (np.float64(2.0), "float(value)"), (np.float32(2.0), "float(value)"), (np.int64(2), "int(value)"),
    (np.bool_(True), "bool(value)"),
])
def test_numpy_scalars_are_refused_as_type_errors_naming_their_place(value, python):
    for check in (pfig.validate, pfig.dumps):
        with pytest.raises(TypeError, match=r"figure\.panels\[0\]\.height: .* is a numpy .*Python") as caught:
            check(package(panel(height=value)))
        assert python in str(caught.value)
    with pytest.raises(TypeError, match=r"^lineWidth: .*numpy float32"):
        pfig.validate(pfig.Line(data=D, y="v", line_width=np.float32(1.0)))
    with pytest.raises(TypeError, match=r"\.start\[0\]: .*numpy"):
        pfig.dumps(package(panel(decorations=[pfig.Arrow(start=(np.float64(1.0), 2.0), end=(1.0, 2.0))])))


def test_a_model_field_holds_the_classes_it_names():
    bad(package(panel(x=pfig.NumberRange(lower=0, upper=1))), "figure.panels[0].x",
        "must be an object of kind 'continuous', 'time' or 'discrete', not a 'number'")
    bad(package(panel(line(fill="red")), datasets=HELD), f"{A0}.fill", "must be an object")
    bad(package(panel(None)), "figure.panels[0].artists[0]", "null")


def test_a_required_field_left_as_none_is_missing():
    bad(package(pfig.Panel(id="p", x=None, y=C())), "figure.panels[0].x", "is missing")


# --- decorations -------------------------------------------------------------------------------


@pytest.mark.parametrize("decoration, x, y, path, said", [
    (pfig.XSpan(range=TIMES), C(), C(), "range", "a time range does not fit the panel's continuous axis"),
    (pfig.YSpan(range=N(lower=0, upper=1)), C(), T(), "range", "does not fit"),
    (pfig.XSpan(range=N(lower=0, upper=1)), X(), C(), "range", "a discrete axis takes no ranges"),
    (pfig.XSpan(range=N(lower=0, upper=1), line_width=0), C(), C(), "lineWidth", "greater than 0"),
    (pfig.YSpan(range=N(lower=0, upper=1), alpha=3), C(), C(), "alpha", "within 0..1"),
    (pfig.Rect(x_range=N(lower=0, upper=0), y_range=N(lower=0, upper=1)), C(), C(), "xRange", "equal bounds"),
    (pfig.Rect(x_range=TIMES, y_range=pfig.TimeRange(start="2026-01-01T01:00:00+01:00",
                                                      end="2026-01-01T00:00:00Z")), T(), T(), "yRange", "equal"),
    (pfig.Rect(x_range=N(lower=0, upper=1), y_range=TIMES), C(), C(), "yRange", "does not fit"),
    (pfig.Arrow(start=(0, 0), end=(1, 1)), T(), C(), "", "both continuous"),
    (pfig.Arrow(start=(0, 0), end=(1, 1)), C(), X(), "", "both continuous"),
    (pfig.Arrow(start=(0, 0), end=(1, 1), label_at="end"), C(), C(), "labelAt", "not one of"),
    (pfig.Arrow(start=(0,), end=(1, 1)), C(), C(), "start", "a list of 2"),
])
def test_decoration_rules(decoration, x, y, path, said):
    where = "figure.panels[0].decorations[0]" + (f".{path}" if path else "")
    bad(package(panel(x=x, y=y, decorations=[decoration])), where, said)


def test_a_span_of_equal_bounds_is_a_line():
    good(package(panel(decorations=[pfig.XSpan(range=N(lower=1, upper=1)), pfig.YSpan(range=N(lower=0, upper=1)),
                                    pfig.Arrow(start=(1, 2), end=(1, 2), label="here", label_at="middle")])))


# --- parameters, forms, visibleWhen ----------------------------------------------------------------


REGION = pfig.DiscreteParameter(id="region", label="Region", default="n",
                                options=[pfig.Option(value="n", label="North"), pfig.Option(value="s", label="South")])
SEASON = pfig.IntegerParameter(id="season", label="Season", min=1, max=4, default=1)
LEVEL = pfig.FloatParameter(id="level", label="Level", min=0, max=1, default=0.5)


def with_parameters(*artists, parameters, forms=()):
    return package(panel(*artists), datasets=HELD, parameters=parameters, forms=forms)


def test_parameters_are_those_the_figure_uses():
    bad(with_parameters(line(), parameters=[REGION]), "parameters[0]", "set by no control and read by no visibleWhen")
    bad(with_parameters(line(visible_when=pfig.VisibleWhen(parameter="region", equals="n")), parameters=[]),
        f"{A0}.visibleWhen.parameter", "not one of the package's parameters")
    good(with_parameters(line(visible_when=pfig.VisibleWhen(parameter="region", equals="s")), parameters=[REGION]))
    good(with_parameters(line(), parameters=[LEVEL], forms=[pfig.Form(controls=[pfig.Slider(parameter="level")])]))


@pytest.mark.parametrize("parameter, path, said", [
    (pfig.DiscreteParameter(id="r", label="R", default="a", options=[]), "options", "not empty"),
    (pfig.DiscreteParameter(id="r", label="R", default="a", options=[pfig.Option(value="a", label="A"),
                                                                     pfig.Option(value="a", label="B")]),
     "options[1].value", "an option already"),
    (pfig.DiscreteParameter(id="r", label="R", default="z", options=[pfig.Option(value="a", label="A")]),
     "default", "not one of the options"),
    (pfig.IntegerParameter(id="r", label="R", min=2, max=1, default=1), "min", "greater than max"),
    (pfig.IntegerParameter(id="r", label="R", min=1, max=3, default=4), "default", "outside min..max"),
    (pfig.IntegerParameter(id="r", label="R", min=1, max=3, default=1.5), "default", "must be an integer"),
    (pfig.FloatParameter(id="r", label="R", min=0, max=1, default=-0.5), "default", "outside"),
])
def test_parameter_rules(parameter, path, said):
    control = pfig.Dropdown(parameter="r") if isinstance(parameter, pfig.DiscreteParameter) else \
        pfig.Slider(parameter="r")
    bad(with_parameters(line(), parameters=[parameter], forms=[pfig.Form(controls=[control])]),
        f"parameters[0].{path}", said)


def test_parameter_ids_are_unique():
    bad(with_parameters(line(), parameters=[REGION, REGION],
                        forms=[pfig.Form(controls=[pfig.Dropdown(parameter="region")])]), "parameters[1].id")


@pytest.mark.parametrize("control, parameter, said", [
    (pfig.Dropdown(parameter="season"), SEASON, "a dropdown sets a discrete parameter"),
    (pfig.Slider(parameter="region"), REGION, "a slider sets an integer or float parameter"),
    (pfig.Slider(parameter="nothing"), SEASON, "not one of the package's parameters"),
])
def test_control_rules(control, parameter, said):
    bad(with_parameters(line(), parameters=[parameter], forms=[pfig.Form(controls=[control])]),
        "figure.forms[0].controls[0].parameter", said)


def test_a_form_has_a_control():
    bad(with_parameters(line(), parameters=[], forms=[pfig.Form(controls=[])]), "figure.forms[0].controls",
        "not empty")


@pytest.mark.parametrize("condition, parameter, path, said", [
    (pfig.VisibleWhen(parameter="level", equals=1), LEVEL, "parameter", "equality of floats"),
    (pfig.VisibleWhen(parameter="region", equals="x"), REGION, "equals", "not one of 'region''s option values"),
    (pfig.VisibleWhen(parameter="region", equals=1), REGION, "equals", "not one of"),
    (pfig.VisibleWhen(parameter="season", equals="1"), SEASON, "equals", "equals is an integer"),
    (pfig.VisibleWhen(parameter="season", equals=5), SEASON, "equals", "outside 'season''s range"),
    (pfig.VisibleWhen(parameter="season", equals=True), SEASON, "equals", "must be"),
    (pfig.VisibleWhen(parameter="season", equals=1.0), SEASON, "equals", "must be"),
])
def test_visible_when_rules(condition, parameter, path, said):
    bad(with_parameters(line(visible_when=condition), parameters=[parameter]), f"{A0}.visibleWhen.{path}", said)


def test_visible_when_on_an_integer_parameter():
    good(with_parameters(line(visible_when=pfig.VisibleWhen(parameter="season", equals=4)), parameters=[SEASON]))


# --- tables and maps ---------------------------------------------------------------------------


@pytest.mark.parametrize("table, path, said", [
    (pfig.Table(data="x"), "data", "not one of the package's datasets"),
    (pfig.Table(data=D, columns=[]), "columns", "not empty"),
    (pfig.Table(data=D, columns=["a", "a"]), "columns", "without repeats"),
    (pfig.Table(data=D, row_limit=0), "rowLimit", "1 or more"),
    (pfig.Table(data=D, columns=["a"], column_formats=[pfig.ColumnFormat(column="b")]), "columnFormats[0].column",
     "not one of the table's columns"),
    (pfig.Table(data=D, column_formats=[pfig.ColumnFormat(column="a"), pfig.ColumnFormat(column="a")]),
     "columnFormats[1].column", "formatted already"),
    (pfig.Table(data=D, column_formats=[pfig.ColumnFormat(column="a", format=".2q")]), "columnFormats[0].format",
     "not a Python format spec"),
    (pfig.Table(data=D, column_formats=[pfig.ColumnFormat(column="a", alignment="Left")]),
     "columnFormats[0].alignment", "not one of"),
    (pfig.Table(data=D, column_formats=[pfig.ColumnFormat(column="a", width=pfig.Share(value=0))]),
     "columnFormats[0].width.value", "greater than 0"),
    (pfig.Table(data=D, column_formats=[pfig.ColumnFormat(column="a", width=pfig.Percent(value=5))]),
     "columnFormats[0].width", "kind 'auto', 'mm' or 'share'"),
    (pfig.Table(data=D, header_style=["bold", "bold"]), "headerStyle", "without repeats"),
    (pfig.Table(data=D, header_style=["Bold"]), "headerStyle[0]", "not one of"),
    (pfig.Table(data=D, cell_styles=[pfig.CellStyle(styles=[])]), "cellStyles[0].styles", "not empty"),
    (pfig.Table(data=D, cell_styles=[pfig.CellStyle(styles=["bold"], row=-1)]), "cellStyles[0].row", "0 or more"),
])
def test_table_rules(table, path, said):
    bad(package(table=table, datasets=HELD), f"figure.table.{path}", said)


def test_a_table_that_follows_the_rules():
    good(package(table=pfig.Table(
        data=D, title="T", columns=["a", "b"], row_limit=5, header_style=["bold", "italic"],
        column_formats=[pfig.ColumnFormat(column="a", format=".2f", alignment="center", width=pfig.Auto()),
                        pfig.ColumnFormat(column="b", width=pfig.Millimetres(value=12))],
        cell_styles=[pfig.CellStyle(styles=["italic"], row=0), pfig.CellStyle(styles=["bold"], column=1)]),
        datasets=HELD))


@pytest.mark.parametrize("map_, path, said", [
    (pfig.Map(), "points", "at least one layer or set of points"),
    (pfig.Map(layers=[pfig.GeoJsonLayer(file="coast.geojson")]), "layers[0].file", "maps/<name>.geojson"),
    (pfig.Map(layers=[pfig.GeoJsonLayer(file="maps/.geojson")]), "layers[0].file", "maps/<name>.geojson"),
    (pfig.Map(layers=[pfig.GeoJsonLayer(file="maps/a/b.geojson")]), "layers[0].file", "maps/<name>.geojson"),
    (pfig.Map(layers=[pfig.GeoJsonLayer(file="maps/a.json")]), "layers[0].file", "maps/<name>.geojson"),
    (pfig.Map(layers=[pfig.GeoJsonLayer(file="maps/a.geojson", fill="C0")]), "layers[0].fill", "a colour"),
    (pfig.Map(layers=[pfig.GeoJsonLayer(file="maps/a.geojson", alpha=2)]), "layers[0].alpha", "within 0..1"),
    (pfig.Map(points=[pfig.MapPoints(data="x", longitude="lon", latitude="lat")]), "points[0].data", "not one of"),
    (pfig.Map(points=[pfig.MapPoints(data=D, longitude="lon", latitude="lat")],
              limits=pfig.MapLimits(longitude_lower=1, longitude_upper=0, latitude_lower=0, latitude_upper=1)),
     "limits.longitudeLower", "greater than longitudeUpper"),
    (pfig.Map(points=[pfig.MapPoints(data=D, longitude="lon", latitude="lat")],
              limits=pfig.MapLimits(longitude_lower=0, longitude_upper=1, latitude_lower=2, latitude_upper=1)),
     "limits.latitudeLower", "greater than latitudeUpper"),
])
def test_map_rules(map_, path, said):
    bad(package(map=map_, datasets=HELD), f"figure.map.{path}", said)


def test_a_map_of_layers_alone_follows_the_rules():
    good(package(map=pfig.Map(layers=[pfig.GeoJsonLayer(file="maps/coast-2.geojson", label="Coast", fill="#eeeeee",
                                                        stroke="grey", alpha=0.75)])))


def test_a_map_layer_is_of_kind_geojson():
    doc = document("07-map.spec.json")
    doc["figure"]["map"]["layers"][0]["kind"] = "tiles"
    refused(doc, "figure.map.layers[0].kind", "'tiles' is not one of 'geoJson'")


# --- views ---------------------------------------------------------------------------------------


def test_views():
    bad(package(panel(), views=[]), "views", "not empty")
    bad(package(panel(), views=[pfig.View(id="v", actions=[pfig.SetLimits(panel="q", axis="x",
                                                                          range=N(lower=0, upper=1))])]),
        "views[0].actions[0].panel", "not one of the figure's panels")
    bad(package(panel(), views=[pfig.View(id="v", actions=[pfig.SetLimits(panel="p", axis="x", range=TIMES)])]),
        "views[0].actions[0].range", "does not fit")
    bad(package(panel(), views=[pfig.View(id="v", actions=[pfig.SetLimits(panel="p", axis="z",
                                                                          range=N(lower=0, upper=1))])]),
        "views[0].actions[0].axis", "not one of 'x', 'y'")
    bad(package(panel(y=C(scale="log")), views=[pfig.View(id="v", actions=[
        pfig.SetLimits(panel="p", axis="y", range=N(lower=-1, upper=1))])]), "views[0].actions[0].range", "log")
    bad(package(panel(x=T()), views=[pfig.View(id="v", actions=[
        pfig.AddDecoration(panel="p", decoration=pfig.Arrow(start=(0, 0), end=(1, 1)))])]),
        "views[0].actions[0].decoration", "both continuous")
    good(package(panel(x=T()), views=[pfig.View(id="v", actions=[
        pfig.SetLimits(panel="p", axis="x", range=TIMES),
        pfig.AddDecoration(panel="p", decoration=pfig.XSpan(range=TIMES, label="a day"))])]))


def test_a_view_action_has_no_figure_reference():
    doc = document("01-time-series.spec.json")
    doc["views"][1]["actions"][0]["ref"] = "rig-day"
    refused(doc, "views[1].actions[0].ref", "is not a field of a 'setLimits'")


def test_dumps_refuses_a_document_loads_would():
    value = loads(document("02-phase-plot.spec.json"))
    broken = pfig.FigurePackage(datasets=value.datasets, parameters=value.parameters, views=[],
                                figure=value.figure)
    bad(broken, "views", "not empty")


def test_validate_checks_any_object_of_the_model_by_itself():
    pfig.validate(pfig.Line(data="readings", y="a"))
    with pytest.raises(pfig.FormatError, match="^color: 'C1'"):
        pfig.validate(pfig.Line(data="readings", y="a", color="C1"))
    with pytest.raises(pfig.FormatError, match=r"^artists\[0\]\.color"):
        pfig.validate(pfig.Panel(id="p", x=pfig.ContinuousAxis(), y=pfig.ContinuousAxis(),
                                 artists=[pfig.Line(data="readings", y="a", color="C1")]))
    with pytest.raises(TypeError, match="not dict"):
        pfig.validate({"kind": "line"})


@pytest.mark.parametrize("artist", [
    pfig.Line(y="v"), pfig.Scatter(y="v"), pfig.Stem(y="v"), pfig.TimeSeries(y="v"), pfig.Image(image="frame"),
])
def test_an_artist_is_made_without_its_data_and_bound_later_but_a_document_needs_it(artist):
    assert artist.data is None
    bad(package(panel(artist)), f"{A0}.data", "is missing: it is required")
    with pytest.raises(pfig.FormatError, match="data: is missing"):
        pfig.validate(artist)
    bound = dataclasses.replace(artist, data=D)
    assert bound.data == D
    pfig.validate(bound)
