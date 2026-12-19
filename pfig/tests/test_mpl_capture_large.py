"""Large series through capture: a dataset plotted with `ax.series`, a big
`plot()` written with seriessource's RecordingWriter, and an unmodified
lightspeed script's `plot_series` taken in by a CapturingAxes through the
`__lightspeed_plot_series__` hook. Each is checked in the preview and in
what is drawn from the written package."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import h5py
import lightspeed.mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
import seriessource as ss
from mpl_helpers import drawn

import pfig
import pfig.mpl
from pfig.mpl import capturing as capture_module
from pfig.mpl.data import Dataset, as_dataset

N = 5_000


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    # Small enough for a quick test, large enough to be reduced to an envelope.
    monkeypatch.setattr(capture_module, "LARGE_SERIES_POINTS", 2_000)
    yield
    plt.close("all")


def _recording(tmp_path: Path) -> Path:
    path = tmp_path / "rec.h5"
    with h5py.File(path, "w") as handle:
        handle["/t"] = np.linspace(0.0, 100.0, N)
        handle["/v"] = np.sin(np.linspace(0.0, 60.0, N))
    return path


def _hdf(id: str, path: Path, columns: dict, **options) -> Dataset:
    """A dataset of an HDF5 file's arrays, described where it is (`ss.from_hdf5`) and checked."""
    return as_dataset(ss.from_hdf5(path, columns, table=id, id=id, **options))


def _envelope_points(axes) -> int:
    return max(len(line.get_xdata()) for line in axes.get_lines())


def _datasets(parts) -> list[Dataset]:
    """The datasets a figure brings: those it refers to, then its own."""
    return [*parts.shared, *parts.datasets]


def _only_dataset(parts) -> Dataset:
    [dataset] = _datasets(parts)
    return dataset


def test_a_dataset_is_plotted_as_a_series_and_added_with_the_figure(tmp_path: Path) -> None:
    source = _hdf("rec", _recording(tmp_path), {"v": "/v", "t": "/t"}, x="t")
    fig, (top, bottom) = pfig.mpl.subplots(2, 1, sharex=True)
    plot = top.series(source, "v", label="V", color="C1")
    bottom.plot([0.0, 50.0, 100.0], [1.0, 0.0, 1.0])
    assert isinstance(plot, lightspeed.mpl.SeriesPlot)
    assert _envelope_points(top.mpl_axes) < N

    figure, model, parts = drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    # The bottom panel's points are the figure's own dataset; the series is rec's.
    assert sorted(dataset.id for dataset in _datasets(parts)) == ["fig-data", "rec"]
    assert any(isinstance(artist, pfig.TimeSeries) for artist in model.panels[0].artists)
    assert figure.axes[0].get_xlim() == pytest.approx(top.mpl_axes.get_xlim())


def test_a_big_plot_with_exactly_equal_steps_is_a_series_on_a_range_of_numbers(tmp_path: Path) -> None:
    x = np.arange(N) * 0.5
    fig, ax = pfig.mpl.subplots()
    [line] = ax.plot(x, np.sin(x / 40), "g", label="big", name="wave")
    assert len(line.get_xdata()) < N  # an envelope, not N points

    figure, model, parts = drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    source = _only_dataset(parts)
    assert source.id == "fig-data-wave"
    [table] = source.spec.tables
    assert table.x == "x" and table.columns["x"].dtype == "double"
    assert table.parts[0].arrays["x"] == ss.Range("0", "0.5")
    assert figure.axes[0].get_xlim() == pytest.approx(ax.mpl_axes.get_xlim())


def test_a_big_plot_over_a_linspace_keeps_its_x(tmp_path: Path) -> None:
    # linspace's steps differ in their last bits: 15.3 makes a range only of
    # exactly equal steps, so x is a stored x column.
    x = np.linspace(0.0, 2.0, N)
    fig, ax = pfig.mpl.subplots()
    ax.plot(x, np.cos(x))
    figure, model, parts = drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    source = _only_dataset(parts)
    [table] = source.spec.tables
    assert table.x == "x" and not isinstance(table.parts[0].arrays["x"], ss.Range)
    assert np.array_equal(source["x"], x)
    assert figure.axes[0].get_xlim() == pytest.approx(ax.mpl_axes.get_xlim())


def test_a_big_plot_over_dates_is_a_series_on_a_time_axis(tmp_path: Path) -> None:
    days = np.datetime64("2026-01-01") + np.arange(N).astype("timedelta64[m]")
    fig, ax = pfig.mpl.subplots()
    ax.plot(days, np.sin(np.arange(N) / 100))
    figure, model, parts = drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    [table] = _only_dataset(parts).spec.tables
    assert table.parts[0].arrays["x"].step == "60000000000 ns"
    assert ss.axis_kind(table) == "utc"
    assert isinstance(model.panels[0].x, pfig.TimeAxis)
    assert figure.axes[0].get_xlim() == pytest.approx(ax.mpl_axes.get_xlim())


def test_a_big_plot_over_irregular_dates_keeps_each_instant(tmp_path: Path) -> None:
    gaps = np.random.default_rng(3).integers(1, 120, N).astype("timedelta64[s]")
    instants = np.datetime64("2026-03-01T00:00:00") + np.cumsum(gaps)
    fig, ax = pfig.mpl.subplots()
    ax.plot(instants, np.arange(float(N)))
    figure, model, parts = drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    source = _only_dataset(parts)
    [table] = source.spec.tables
    assert table.x == "x" and table.columns["x"].dtype == "datetime"
    assert np.array_equal(source["x"], instants.astype("datetime64[ns]"))
    assert figure.axes[0].get_xlim() == pytest.approx(ax.mpl_axes.get_xlim())


def test_a_big_plot_over_whole_days_is_a_series_on_a_calendar_day_axis(tmp_path: Path) -> None:
    # Days are placed as lightspeed places them, days since 1970, so a large
    # series of dates draws where a line of them would.
    days = np.datetime64("1990-01-01") + np.arange(N).astype("timedelta64[D]")
    fig, ax = pfig.mpl.subplots()
    ax.plot(days, np.sin(np.arange(N) / 100), large=True)
    figure, model, parts = drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    [table] = _only_dataset(parts).spec.tables
    assert table.columns["x"].dtype == "date" and table.parts[0].arrays["x"] == ss.Range("1990-01-01", "1 day")
    assert ss.axis_kind(table) == "dates"
    assert model.panels[0].x.calendar == "day"
    first = float((days[0] - np.datetime64("1970-01-01")).astype(int))
    assert figure.axes[0].get_xlim() == pytest.approx(ax.mpl_axes.get_xlim())
    assert figure.axes[0].get_xlim()[0] <= first < figure.axes[0].get_xlim()[1]


def test_a_big_plot_over_days_unevenly_spaced_keeps_each_day(tmp_path: Path) -> None:
    gaps = np.random.default_rng(4).integers(0, 3, N).astype("timedelta64[D]")
    days = np.datetime64("2001-01-01") + np.cumsum(gaps)
    fig, ax = pfig.mpl.subplots()
    ax.plot(days, np.arange(float(N)), large=True)
    figure, model, parts = drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    source = _only_dataset(parts)
    [table] = source.spec.tables
    assert table.x == "x" and table.columns["x"].dtype == "date"
    assert np.array_equal(source["x"], days)
    assert figure.axes[0].get_xlim() == pytest.approx(ax.mpl_axes.get_xlim())


def test_a_dataset_of_days_drawn_as_a_series_shares_the_axis_with_a_line_of_them(tmp_path: Path) -> None:
    from pfig.mpl.data import column, csv_dataset

    days = np.datetime64("2024-01-01") + np.arange(30).astype("timedelta64[D]")
    daily = csv_dataset(id="daily", columns={"day": column(list(days), dtype="date"), "v": np.arange(30.0).tolist()},
                        x="day")
    fig, ax = pfig.mpl.subplots()
    ax.series(daily, "v")
    ax.plot(days[::7], np.arange(5.0))
    figure, model, parts = drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    assert model.panels[0].x.calendar == "day"
    lines = [line for line in figure.axes[0].lines if len(line.get_xdata()) == 5]
    assert lines and lines[0].get_xdata()[0] == float((days[0] - np.datetime64("1970-01-01")).astype(int))


def test_unsorted_or_opted_out_points_stay_a_line(tmp_path: Path) -> None:
    x = np.random.default_rng(2).uniform(0.0, 1.0, N)
    _, ax = pfig.mpl.subplots()
    with pytest.warns(pfig.mpl.CaptureWarning, match="unsorted"):
        ax.plot(x, x)
    ax.plot(np.sort(x), x, large=False)
    assert len(ax.recorded_artists(pfig.Line)) == 2 and not ax.recorded_artists(pfig.TimeSeries)


def test_large_true_raises_for_points_that_cannot_be_a_series() -> None:
    # Asked for by name, a large series is made or refused: never a quiet line.
    x = np.random.default_rng(2).uniform(0.0, 1.0, 10)
    _, ax = pfig.mpl.subplots()
    with pytest.raises(ValueError, match=r"large=True.*unsorted"):
        ax.plot(x, x, large=True)
    with pytest.raises(ValueError, match=r"large=True.*monthly axis"):
        ax.plot(np.arange("2024-01", "2024-11", dtype="datetime64[M]"), x, large=True)
    assert not ax.recorded_artists()


def test_line_styling_a_series_cannot_show_warns() -> None:
    _, ax = pfig.mpl.subplots()
    with pytest.warns(pfig.mpl.CaptureWarning, match="marker='o'"):
        ax.plot(np.arange(float(N)), np.zeros(N), "o")


@pytest.mark.parametrize("method", ["plot", "scatter", "stem"])
def test_line_scatter_and_stem_refuse_more_than_a_million_rows(method: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capture_module, "MAX_ARTIST_ROWS", 10)
    _, ax = pfig.mpl.subplots()
    with pytest.raises(ValueError, match="timeSeries|series"):
        getattr(ax, method)(np.arange(11.0), np.arange(11.0), **({"large": False} if method == "plot" else {}))


def _ssrec(tmp_path: Path, step: str = "0.25", start: str = "5") -> ss.RecordingSpec:
    with ss.RecordingWriter(tmp_path / "raw.h5", id="raw") as out:
        x = [] if " " in step else [ss.Column("time", "double")]
        out.table("raw", step=step, start=start, columns=[*x, ss.Column("y", "double")])
        out.write("raw", {"y": np.random.default_rng(0).normal(size=N)})
    return out.spec


def test_plot_series_in_an_unmodified_lightspeed_script_is_captured(tmp_path: Path) -> None:
    spec = _ssrec(tmp_path)
    with pfig.mpl.capture() as figures:
        _, ax = plt.subplots()
        plot = lightspeed.mpl.plot_series(ax, spec, label="noise")
    assert isinstance(plot, lightspeed.mpl.SeriesPlot)

    figure, model, parts = drawn(figures[0].configure(id="fig", title="Fig"), tmp_path)
    source = _only_dataset(parts)
    # The hook records the spec it was given, as it stands.
    assert source.spec.data_sha256() == spec.data_sha256()
    assert figure.axes[0].get_xlim() == pytest.approx(ax.mpl_axes.get_xlim())


def test_plot_series_over_a_moment_index_is_on_a_time_axis(tmp_path: Path) -> None:
    spec = _ssrec(tmp_path, "1 ms", "2026-09-19T00:00:00Z")
    fig, ax = pfig.mpl.subplots()
    lightspeed.mpl.plot_series(ax, spec)
    figure, model, parts = drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    assert isinstance(model.panels[0].x, pfig.TimeAxis)


def test_plot_series_keeps_status_codes(tmp_path: Path) -> None:
    path = tmp_path / "s.h5"
    with h5py.File(path, "w") as handle:
        handle["/y"] = np.arange(float(N))
        handle["/status"] = np.where(np.arange(N) % 100 == 0, 2, 0).astype("i1")
    codes = [ss.StatusCode(0, "valid", label="ok"), ss.StatusCode(2, "absent", label="dropout", marker="circle", color="#ff0000")]
    spec = _hdf("s", path, {"y": "/y"}, status={"y": "/status"}, codes=codes).spec
    fig, ax = pfig.mpl.subplots()
    lightspeed.mpl.plot_series(ax, spec, "y")
    figure, model, parts = drawn(fig.configure(id="fig", title="Fig"), tmp_path)
    source = _only_dataset(parts)
    assert [(code.code, code.meaning, code.label, code.marker) for code in source.spec.status_codes] == [
        (0, "valid", "ok", None),
        (2, "absent", "dropout", "circle"),
    ]


def test_a_series_after_the_figure_is_built_draws_in_the_preview_only(tmp_path: Path) -> None:
    source = _hdf("rec", _recording(tmp_path), {"v": "/v"})
    fig, ax = pfig.mpl.subplots()
    ax.plot([0.0, 1.0], [0.0, 1.0])
    parts = fig.configure(id="fig", title="Fig").to_figure()
    with pytest.warns(pfig.mpl.CaptureWarning, match="already built"):
        ax.series(source, "v")
    assert [dataset.id for dataset in _datasets(parts)] == ["fig-data"]


def test_a_regular_float_index_places_csv_rows(tmp_path: Path) -> None:
    from pfig.mpl.data import csv_dataset, read_table

    dataset = csv_dataset(id="d", columns={"y": [1.0, 2.0, 3.0]}, x=ss.Column("x", "double"), step=0.25,
                          start=1.5)
    assert read_table(dataset.spec, ["y"], x=True).x.tolist() == [1.5, 1.75, 2.0]
    with pytest.raises(Exception, match="step"):
        csv_dataset(id="e", columns={"y": [1.0]}, x=ss.Column("x", "double"), step=0.0, start=0.0)
