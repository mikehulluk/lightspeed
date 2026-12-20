"""figo.mpl.draw and preview_png: a figure package drawn as any reader draws it."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import seriessource as ss
from matplotlib.figure import Figure

import figo
import figo.mpl
from figo.mpl.drawing import render_figure_view
from figo.mpl.source import Source
from figo.mpl.write import write_figo


def _recording(folder: Path) -> ss.RecordingSpec:
    with ss.RecordingWriter(folder / "run.csv", id="run") as out:
        out.table("run", columns=[ss.Column("t", "double"), ss.Column("v", "double"), ss.Column("w", "double")], x="t")
        out.write("run", {"t": np.arange(10.0), "v": np.arange(10.0) ** 2, "w": -np.arange(10.0)})
    return out.spec


def _package(spec: ss.RecordingSpec) -> figo.FigurePackage:
    choice = figo.DiscreteParameter(id="which", label="Which", default="both", options=[
        figo.Option(value="both", label="Both"), figo.Option(value="v", label="v only")])
    return figo.FigurePackage(
        datasets=[figo.HeldDataset.of(spec)],
        parameters=[choice],
        figure=figo.Figure(id="run", title="A run", forms=[figo.Form(controls=[figo.Dropdown(parameter="which")])],
                           panels=[figo.Panel(id="p", x=figo.ContinuousAxis(label="t"), y=figo.ContinuousAxis(label="v"),
                                              artists=[figo.Line(data="run", y="v", label="v"),
                                                       figo.Line(data="run", y="w", label="w", visible_when=figo.VisibleWhen(
                                                           parameter="which", equals="both"))])]),
        views=[figo.View(id="run"), figo.View(id="run-start", actions=[
            figo.SetLimits(panel="p", axis="x", range=figo.NumberRange(lower=0, upper=3))])])


def test_a_package_is_drawn_on_a_figure_of_its_own(tmp_path: Path) -> None:
    spec = _recording(tmp_path)
    figure = figo.mpl.draw(_package(spec), [spec])
    [axes] = figure.axes
    assert axes.get_title() == "A run" and axes.get_xlabel() == "t"
    assert [line.get_label() for line in axes.get_lines()] == ["v", "w"]
    assert np.allclose(axes.get_lines()[0].get_ydata(), np.arange(10.0) ** 2)
    # As wide as the preview's column, as tall as one panel's aspect.
    assert round(figure.get_figwidth() * figure.dpi) == 680


def test_a_view_and_parameters_are_drawn(tmp_path: Path) -> None:
    spec = _recording(tmp_path)
    figure = figo.mpl.draw(_package(spec), {"run": spec}, view="run-start", parameters={"which": "v"})
    [axes] = figure.axes
    assert tuple(float(limit) for limit in axes.get_xlim()) == (0.0, 3.0)
    assert [line.get_label() for line in axes.get_lines()] == ["v"]



def test_render_figure_view_draws_a_view_by_id_or_a_figure_as_written(tmp_path: Path) -> None:
    spec = _recording(tmp_path)
    source = Source({"run": _package(spec)}, {"run": spec})
    viewed, written = Figure(), Figure()
    render_figure_view(source, viewed, view="run-start")
    render_figure_view(source, written, figure="run")
    assert tuple(float(limit) for limit in viewed.axes[0].get_xlim()) == (0.0, 3.0)
    assert tuple(float(limit) for limit in written.axes[0].get_xlim()) != (0.0, 3.0)
    # A view fixes no parameter values: they are given, or the source's.
    render_figure_view(source, viewed, view="run-start", parameter_values={"which": "v"})
    assert [line.get_label() for line in viewed.axes[0].get_lines()] == ["v"]
    with pytest.raises(TypeError, match="exactly one"):
        render_figure_view(source, Figure(), figure="run", view="run-start")
    with pytest.raises(TypeError, match="exactly one"):
        render_figure_view(source, Figure())
    unknown = Figure()
    render_figure_view(source, unknown, view="nope")
    assert [text.get_text() for text in unknown.axes[0].texts] == ["Unknown view: nope"]


def test_an_unknown_view_or_parameter_is_refused(tmp_path: Path) -> None:
    spec = _recording(tmp_path)
    with pytest.raises(KeyError, match="no view 'nope'"):
        figo.mpl.draw(_package(spec), [spec], view="nope")
    with pytest.raises(KeyError, match="no control parameter 'nope'"):
        figo.mpl.draw(_package(spec), [spec], parameters={"nope": 1})


def test_it_draws_on_a_figure_it_is_given(tmp_path: Path) -> None:
    spec = _recording(tmp_path)
    mine = Figure()
    assert figo.mpl.draw(_package(spec), [spec], mine) is mine
    assert len(mine.axes) == 1


def test_an_opened_package_brings_its_recordings(tmp_path: Path) -> None:
    spec = _recording(tmp_path)
    package = _package(spec)
    path = figo.write(tmp_path / "run.figo", package, [spec], preview_png=figo.mpl.preview_png(package, [spec]))
    with figo.open(path) as opened:
        assert len(figo.mpl.draw(opened).axes) == 1


def test_a_preview_is_the_same_bytes_each_time_and_may_say_draft(tmp_path: Path) -> None:
    spec = _recording(tmp_path)
    package = _package(spec)
    first = figo.mpl.preview_png(package, [spec])
    assert first[:4] == b"\x89PNG" and first == figo.mpl.preview_png(package, [spec])
    assert figo.mpl.preview_png(package, [spec], preview=figo.mpl.Preview(draft=True)) != first
    with pytest.raises(ValueError, match="dpi"):
        figo.mpl.Preview(dpi=0)


def test_a_table_figure_is_drawn_as_its_rows(tmp_path: Path) -> None:
    spec = _recording(tmp_path)
    package = figo.FigurePackage(datasets=[figo.HeldDataset.of(spec)], views=[figo.View(id="rows")],
                                 figure=figo.Figure(id="rows", title="Rows", table=figo.Table(data="run", row_limit=3)))
    figure = figo.mpl.draw(package, [spec])
    [axes] = figure.axes
    [table] = axes.tables
    assert table.get_celld()[(0, 0)].get_text().get_text() == "t"
    assert "Showing 3 of 10 rows." in [text.get_text() for text in axes.texts]
    with pytest.raises(ValueError, match="a table"):
        figo.mpl.draw(package, [spec], Figure())


def test_text_is_set_in_the_figure_text_given(tmp_path: Path) -> None:
    spec = _recording(tmp_path)
    default = figo.mpl.FigureText.default()
    bigger = figo.mpl.FigureText(**{**default.__dict__, "title": default.title.copy()})
    bigger.title.set_size(30)
    [axes] = figo.mpl.draw(_package(spec), [spec], text=bigger).axes
    assert axes.title.get_fontsize() == 30


def test_a_source_reads_each_table_once(tmp_path: Path) -> None:
    spec = _recording(tmp_path)
    source = Source({"run": _package(spec)}, {"run": spec})
    first = source.table("run", ["v"], x=True)
    assert source.table("run", ["v"], x=True) is first
    with pytest.raises(ValueError, match="no column 'nope'"):
        source.table("run", ["nope"])


def test_a_captured_figure_is_written_and_its_refusals_are_figos(tmp_path: Path) -> None:
    fig, ax = figo.mpl.subplots()
    ax.plot([0.0, 1.0, 2.0], [1.0, 0.0, 1.0], label="v")
    fig.configure(id="f", title="F")
    path = fig.write_figo(tmp_path / "f.figo")
    with figo.open(path) as opened:
        assert opened.package.figure.id == "f" and [view.id for view in opened.package.views] == ["f"]
    with pytest.raises(figo.PackageError, match="a figure package is named"):
        write_figo(fig.to_figure(), tmp_path / "f.png")
