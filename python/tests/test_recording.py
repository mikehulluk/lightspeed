"""Plotting seriessource RecordingSpecs (doc/seriessource.md, section 13.2)."""

from __future__ import annotations

import gc
import os
import shutil
import time
from pathlib import Path

import h5py
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pytest
import seriessource as ss
from conftest import npy_spec
from matplotlib.backend_bases import CloseEvent

import lightspeed
import lightspeed.mpl
from lightspeed.status import FIRST_DECLARED_KIND, NAN_KIND


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _rows_drawn(plot) -> np.ndarray:
    y = np.asarray(plot.lines[0].get_ydata())
    return y[~np.isnan(y)]


# --- keys ---------------------------------------------------------------------------


def test_a_key_is_worked_out_without_opening_a_file(tmp_path: Path, monkeypatch, chunk_size) -> None:
    np.save(tmp_path / "y.npy", np.arange(100.0))
    unchecked = ss.from_npy(tmp_path / "y.npy", step="1 ms")
    checked = unchecked.checked()

    def refuse(*args, **kwargs):
        raise AssertionError("a file was opened")

    monkeypatch.setattr(ss.arrays._Core, "__init__", refuse)
    monkeypatch.setattr(np, "load", refuse)
    keys = {lightspeed.pyramid_keys(spec)[0] for spec in (unchecked, checked)}
    assert len(keys) == 2 and all(len(key) == 32 for key in keys)
    # Asked again, the same.
    assert lightspeed.pyramid_keys(checked) == lightspeed.pyramid_keys(checked)
    chunk_size(16)
    assert lightspeed.pyramid_keys(checked)[0] not in keys


def test_a_moved_checked_file_keeps_its_pyramid(tmp_path: Path) -> None:
    here, there = tmp_path / "here", tmp_path / "there"
    here.mkdir()
    np.save(here / "y.npy", np.random.default_rng(0).normal(size=50_000))
    ss.from_npy(here / "y.npy", step="1 ms").checked().save(here / "spec.ssrec")
    first = ss.load(here / "spec.ssrec")
    built: list = []
    lightspeed.RecordingView(first, cache_folder=tmp_path / "cache", progress=lambda *a: built.append(a)).close()
    assert built

    shutil.move(here, there)
    moved = ss.load(there / "spec.ssrec")
    assert lightspeed.pyramid_keys(moved) == lightspeed.pyramid_keys(first)
    built.clear()
    with lightspeed.RecordingView(moved, cache_folder=tmp_path / "cache", progress=lambda *a: built.append(a)) as view:
        assert built == []
        assert view.frame(0, 0.01, 100).y_min[0] == np.load(there / "y.npy")[0]


def test_an_unchecked_file_touched_is_built_again(tmp_path: Path) -> None:
    np.save(tmp_path / "y.npy", np.arange(1000.0))
    built: list = []
    spec = ss.from_npy(tmp_path / "y.npy", step="1 ms")
    lightspeed.RecordingView(spec, cache_folder=tmp_path / "cache", progress=lambda *a: built.append(a)).close()
    lightspeed.RecordingView(spec, cache_folder=tmp_path / "cache", progress=lambda *a: built.append(a)).close()
    assert len(built) == 1
    before = lightspeed.pyramid_keys(spec)
    stat = (tmp_path / "y.npy").stat()
    os.utime(tmp_path / "y.npy", ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    # Its identity is its path, size and times: touched, it is another file.
    assert lightspeed.pyramid_keys(spec) != before
    lightspeed.RecordingView(spec, cache_folder=tmp_path / "cache", progress=lambda *a: built.append(a)).close()
    assert len(built) == 2
    assert len(list((tmp_path / "cache").glob("*.h5"))) == 2


def test_the_key_holds_what_the_status_codes_mean(tmp_path: Path) -> None:
    codes = [ss.StatusCode(0, "valid", label="ok"), ss.StatusCode(1, "absent", label="gone")]
    spec = npy_spec(tmp_path, np.arange(10.0), status=np.zeros(10, np.uint8), codes=codes)
    other = ss.RecordingSpec(id=spec.id, tables=spec.tables, status_codes=[codes[0], ss.StatusCode(1, "valid", label="gone")])
    assert lightspeed.pyramid_keys(spec) != lightspeed.pyramid_keys(other)
    labelled = ss.RecordingSpec(id=spec.id, tables=spec.tables,
                                status_codes=[codes[0], ss.StatusCode(1, "absent", label="off", color="blue")])
    assert lightspeed.pyramid_keys(spec) == lightspeed.pyramid_keys(labelled)  # a label is only drawn


# --- status ------------------------------------------------------------------------


def test_absent_codes_take_mask_bits_in_the_order_they_are_listed(tmp_path: Path, view_of) -> None:
    codes = [ss.StatusCode(0, "valid", label="ok"), ss.StatusCode(7, "absent", label="lost", marker="square", color="blue"),
             ss.StatusCode(1, "valid", label="fine"), ss.StatusCode(3, "absent", label="off")]
    status = np.zeros(4096, np.int64)
    status[100], status[200], status[300] = 7, 3, 1
    values = np.arange(4096.0)
    values[400] = np.nan
    view = view_of(npy_spec(tmp_path, values, status=status, codes=codes), chunk_size=8)
    near = view.frame(90, 410, width_px=2000)
    assert not near.envelope
    assert {kind: list(x) for kind, (x, _) in near.marks.items()} == {
        FIRST_DECLARED_KIND: [100.0], FIRST_DECLARED_KIND + 1: [200.0], NAN_KIND: [400.0]}
    # Row 300 (code 1, valid) is drawn.
    assert 300.0 in near.x and near.y_min[list(near.x).index(300.0)] == 300.0
    styles = view.missing_styles()
    assert (styles[FIRST_DECLARED_KIND].label, styles[FIRST_DECLARED_KIND].marker,
            styles[FIRST_DECLARED_KIND].color) == ("lost", "square", "blue")
    assert styles[FIRST_DECLARED_KIND + 1].label == "off"
    assert view.missing_styles({3: lightspeed.MissingStyle(label="x")})[FIRST_DECLARED_KIND + 1].label == "x"
    far = view.frame(0, 4096, width_px=8)
    assert set(far.rug) == {NAN_KIND, FIRST_DECLARED_KIND, FIRST_DECLARED_KIND + 1}


def test_plot_pieces_takes_missing_styles_by_status_code(tmp_path: Path, view_of) -> None:
    codes = [ss.StatusCode(0, "valid", label="ok"), ss.StatusCode(7, "absent", label="lost")]
    status = np.zeros(100, np.int64)
    status[50] = 7
    view = view_of(npy_spec(tmp_path, np.arange(100.0), status=status, codes=codes))
    fig, ax = plt.subplots()
    plot = lightspeed.mpl.plot_pieces(ax, view.pieces, missing_styles={7: lightspeed.MissingStyle(label="gone")})
    assert plot.view.missing_styles({7: lightspeed.MissingStyle(label="gone")})[FIRST_DECLARED_KIND].label == "gone"
    with pytest.raises(ValueError, match="status codes \\[3\\]"):
        lightspeed.mpl.plot_pieces(ax, view.pieces, missing_styles={3: lightspeed.MissingStyle()})
    plt.close(fig)


def test_pieces_with_different_status_codes_are_refused(tmp_path: Path, view_of) -> None:
    status = np.zeros(100, np.int64)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = view_of(npy_spec(tmp_path / "a", np.arange(100.0), status=status, codes=[ss.StatusCode(0, "valid", label="ok")]))
    b = view_of(npy_spec(tmp_path / "b", np.arange(100.0), status=status, codes=[ss.StatusCode(0, "valid", label="fine")]))
    with pytest.raises(lightspeed.InvalidSeriesError, match="different status codes"):
        lightspeed.PiecewiseView([a.pieces[0], b.pieces[0]])


def test_an_undeclared_code_raises(tmp_path: Path, view_of) -> None:
    status = np.zeros(100, np.int64)
    status[50] = 9
    with pytest.raises(ss.SourceChangedError, match="status code 9 is not declared"):
        view_of(npy_spec(tmp_path, np.arange(100.0), status=status, codes=[ss.StatusCode(0, "valid", label="ok")]))


# --- parts and joins ---------------------------------------------------------------


def _parts_spec(folder: Path, parts: list[tuple[str, int, dict]]) -> ss.RecordingSpec:
    """Parts of `y` on x ranges of elapsed seconds, 1 ms apart: each part's
    range from `start` (default 0) and `start_row`."""
    for name, rows, _ in parts:
        np.save(folder / name, np.arange(rows, dtype=np.float64) + 1)
    return ss.RecordingSpec(id="r", tables=[ss.Table(
        "t", columns=[ss.Column("time", "double", unit="s"), ss.Column("y", "double")],
        parts=[ss.Part(arrays={"time": ss.Range(where.get("start", 0), "0.001", start_row=where.get("start_row", 0)),
                         "y": ss.Npy(folder / name)}) for name, _, where in parts], x="time")])


def test_part_pieces_gives_the_parts_asked_for_by_number(tmp_path: Path) -> None:
    spec = _parts_spec(tmp_path, [("a.npy", 10, {}), ("b.npy", 10, {"start": 1}), ("c.npy", 10, {"start": 2})])
    pieces, close = lightspeed.part_pieces(spec, parts=[2, 0], cache_folder=tmp_path / "cache")
    assert sorted(pieces) == [0, 2] and [pieces[n].part for n in (0, 2)] == [0, 2]
    assert pieces[2].x_range() == (2.0, 2.009)
    closed = []
    with lightspeed.PiecewiseView(list(pieces.values()), closes=[close, lambda: closed.append(True)]) as view:
        assert view.full_x_range() == (0.0, 2.009)
    assert view.closed and closed == [True]
    view.close()
    assert closed == [True]  # once
    with pytest.raises(ValueError, match="closed"):
        view.frame(0, 1)
    with pytest.raises(ValueError, match="parts 0 to 2, not \\[3\\]"):
        lightspeed.part_pieces(spec, parts=[3], cache_folder=tmp_path / "cache")


def test_parts_running_on_are_joined_and_a_pause_breaks(tmp_path: Path) -> None:
    spec = _parts_spec(tmp_path, [("a.npy", 1000, {}), ("b.npy", 500, {"start_row": 1000}),
                                  ("c.npy", 600, {"start": 2})])
    fig, ax = plt.subplots()
    plot = lightspeed.mpl.plot_series(ax, spec)
    assert [p.joins_previous for p in plot.view.pieces] == [False, True, False]
    assert ax.get_xlim() == (0.0, 2.599)
    ax.set_xlim(0.99, 1.01)  # across a and b: no break
    assert not np.isnan(plot.lines[0].get_ydata()).any()
    ax.set_xlim(1.4, 2.1)    # across b's end and c: a break in the pause
    y = np.asarray(plot.lines[0].get_ydata())
    assert np.isnan(y).sum() == 1
    x = np.asarray(plot.lines[0].get_xdata())
    assert x[np.isnan(y)][0] == pytest.approx((1.499 + 2.0) / 2)
    # Zoomed out, still one break and only one.
    ax.set_xlim(0, 2.6)
    assert np.isnan(plot.lines[0].get_ydata()).sum() == 1


def test_a_part_after_another_breaks_unless_it_joins(tmp_path: Path) -> None:
    # Two trials of stored elapsed seconds, the second 10 s after the first.
    for n, s in ((1, 0), (2, 10)):
        np.save(tmp_path / f"t{n}.npy", s + np.array([0.0, 0.5, 1.0, 4.0, 4.5]))
        np.save(tmp_path / f"y{n}.npy", np.full(5, float(n)))
    spec = ss.RecordingSpec(id="r", tables=[ss.Table(
        "t", columns=[ss.Column("time", "double", unit="s"), ss.Column("y", "double")],
        parts=[ss.Part(arrays={"time": ss.Npy(tmp_path / f"t{n}.npy"), "y": ss.Npy(tmp_path / f"y{n}.npy")})
         for n in (1, 2)], x="time", gap_over="1")])
    plot = lightspeed.mpl.plot_series(plt.subplots()[1], spec, "y")
    x, y = np.asarray(plot.lines[0].get_xdata()), np.asarray(plot.lines[0].get_ydata())
    np.testing.assert_allclose(x[np.isnan(y)], [2.5, 7.25, 12.5])
    np.testing.assert_array_equal(x[~np.isnan(y)], [0, 0.5, 1, 4, 4.5, 10, 10.5, 11, 14, 14.5])


def test_one_series_per_part_and_column(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f["u"], f["v"] = np.arange(100.0), -np.arange(100.0)
    with h5py.File(tmp_path / "b.h5", "w") as f:
        f["u"], f["v"] = np.arange(50.0), -np.arange(50.0)
    spec = ss.RecordingSpec(id="r", tables=[ss.Table(
        "t", columns=[ss.Column("time", "double", unit="s"), ss.Column("u", "double"), ss.Column("v", "double")],
        parts=[ss.Part(arrays={"time": ss.Range(start, 1), **{c: ss.Hdf5(tmp_path / f, f"/{c}") for c in "uv"}})
         for f, start in (("a.h5", 0), ("b.h5", 200))], x="time")])
    keys = {c: lightspeed.pyramid_keys(spec, c) for c in "uv"}
    assert len(set(keys["u"] + keys["v"])) == 4
    with pytest.raises(ValueError, match="more than one column"):
        lightspeed.RecordingView(spec)
    with pytest.raises(ValueError, match="no column 'w'"):
        lightspeed.RecordingView(spec, "w")
    fig, ax = plt.subplots()
    u, v = lightspeed.mpl.plot_series(ax, spec, "u"), lightspeed.mpl.plot_series(ax, spec, "v")
    assert len(u.view.pieces) == len(v.view.pieces) == 2
    assert np.nanmax(u.lines[1].get_ydata()) == 99 and np.nanmin(v.lines[0].get_ydata()) == -99


def test_a_part_with_no_rows_has_no_piece(tmp_path: Path, view_of) -> None:
    spec = _parts_spec(tmp_path, [("a.npy", 100, {}), ("b.npy", 0, {"start": 1})])
    assert len(view_of(spec).pieces) == 1


# --- x -----------------------------------------------------------------------------


def test_axis_kinds() -> None:
    def kind(column: ss.Column | None) -> str:
        columns = [ss.Column("y", "double")] + ([column] if column is not None else [])
        return ss.axis_kind(ss.Table("t", columns=columns, x=column.name if column is not None else None))

    assert kind(ss.Column("t", "double", unit="s")) == "elapsed s"
    assert kind(ss.Column("t", "integer", unit="ms")) == "elapsed ms"
    assert kind(ss.Column("t", "datetime")) == "utc"
    assert kind(ss.Column("t", "date")) == "dates"
    assert kind(ss.Column("t", "calendarPeriod", time_zone="UTC")) == "utc"
    assert kind(ss.Column("t", "double", unit="Hz")) == "number"
    assert kind(ss.Column("t", "double")) == "number"
    assert kind(None) == "number"  # row numbers


def test_one_axes_draws_one_kind_of_x(tmp_path: Path) -> None:
    np.save(tmp_path / "y.npy", np.arange(100.0))
    fig, ax = plt.subplots()
    lightspeed.mpl.plot_series(ax, ss.from_npy(tmp_path / "y.npy", step="1 s"))
    lightspeed.mpl.plot_series(ax, ss.from_npy(tmp_path / "y.npy", step="2 s"))  # the same kind
    built = []
    with pytest.raises(ValueError, match="elapsed s"):
        lightspeed.mpl.plot_series(ax, ss.from_npy(tmp_path / "y.npy", step="1 s", start="2024-01-01T00:00:00Z"),
                               progress=lambda *a: built.append(a))
    assert built == []  # refused before anything was built
    # Axes sharing x share its kind.
    top, bottom = plt.subplots(2, 1, sharex=True)[1]
    lightspeed.mpl.plot_series(top, ss.from_npy(tmp_path / "y.npy"))
    with pytest.raises(ValueError):
        lightspeed.mpl.plot_series(bottom, ss.from_npy(tmp_path / "y.npy", step="1 s"))


def test_a_utc_axis_draws_dates(tmp_path: Path) -> None:
    np.save(tmp_path / "y.npy", np.arange(3600.0))
    spec = ss.from_npy(tmp_path / "y.npy", step="1 s", start="2024-05-01T12:00:00Z")
    fig, ax = plt.subplots()
    plot = lightspeed.mpl.plot_series(ax, spec)
    start, end = (mdates.num2date(x) for x in ax.get_xlim())
    assert start.isoformat() == "2024-05-01T12:00:00+00:00" and end.isoformat() == "2024-05-01T12:59:59+00:00"
    assert isinstance(ax.xaxis.get_major_formatter(), mdates.ConciseDateFormatter)
    assert plot.view.axis_kind == "utc"


def test_date_times_as_nanoseconds(tmp_path: Path) -> None:
    times = np.array(["2024-01-01T00:00", "2024-01-01T06:00", "2024-01-02T00:00"], dtype="datetime64[ns]")
    (tmp_path / "d.csv").write_text("t,y\n" + "".join(f"{t}Z,{k}\n" for k, t in enumerate(times.astype(str))))
    spec = ss.from_csv(tmp_path / 'd.csv', x='t', columns=[ss.Column('t', 'datetime')])
    assert ss.axis_kind(spec.tables[0]) == "utc"
    plot = lightspeed.mpl.plot_series(plt.subplots()[1], spec, "y")
    np.testing.assert_allclose(plot.lines[0].get_xdata(), mdates.date2num(times.astype("datetime64[us]").astype(object)))


def test_calendar_x(tmp_path: Path) -> None:
    (tmp_path / "monthly.csv").write_text("month,rain\n2024-01,81.2\n2024-02,60.4\n2024-03,55.0\n")
    spec = ss.from_csv(tmp_path / 'monthly.csv', x='month', columns=[ss.Column('month', 'calendarPeriod')])
    plot = lightspeed.mpl.plot_series(plt.subplots()[1], spec)
    assert [mdates.num2date(x).date().isoformat() for x in plot.lines[0].get_xdata()] == [
        "2024-01-01", "2024-02-01", "2024-03-01"]

    (tmp_path / "daily.csv").write_text("value\n" + "".join(f"{i}\n" for i in range(5)))
    london = ss.from_csv(tmp_path / 'daily.csv', step='1 day', start='2024-03-30', time_zone='Europe/London')
    plot = lightspeed.mpl.plot_series(plt.subplots()[1], london)
    assert [mdates.num2date(x).isoformat() for x in plot.lines[0].get_xdata()[:3]] == [
        "2024-03-30T00:00:00+00:00", "2024-03-31T00:00:00+00:00", "2024-03-31T23:00:00+00:00"]
    # Zoomed to a window in local time, the rows inside it are drawn.
    ax = plot.ax
    ax.set_xlim(mdates.date2num(np.datetime64("2024-03-31T12:00")), mdates.date2num(np.datetime64("2024-04-02T12:00")))
    assert list(_rows_drawn(plot)) == [2.0, 3.0]

    tokyo = ss.from_csv(tmp_path / 'daily.csv', step='1 day', start='2024-03-30', time_zone='Asia/Tokyo')
    plot = lightspeed.mpl.plot_series(plt.subplots()[1], tokyo)
    assert mdates.num2date(plot.lines[0].get_xdata()[0]).isoformat() == "2024-03-29T15:00:00+00:00"

    anchored = ss.RecordingSpec(id="m", tables=[ss.Table(
        "t", columns=[ss.Column("month", "calendarPeriod", render_anchor="periodEnd"), ss.Column("v", "double")],
        parts=[ss.Part(arrays={"month": ss.Range("2024-01", "1 month"), "v": ss.Csv(tmp_path / "monthly.csv", "rain")})],
        x="month")])
    plot = lightspeed.mpl.plot_series(plt.subplots()[1], anchored)
    assert [mdates.num2date(x).date().isoformat() for x in plot.lines[0].get_xdata()] == [
        "2024-02-01", "2024-03-01", "2024-04-01"]


# --- readers -----------------------------------------------------------------------


def test_at_most_64_readers_are_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parts = [(f"p{k}.npy", 10, {"start": k}) for k in range(150)]
    spec = _parts_spec(tmp_path, parts)
    opened = []
    open_spec = ss.RecordingSpec.open
    monkeypatch.setattr(ss.RecordingSpec, "open", lambda self: opened.append(open_spec(self)) or opened[-1])
    fig, ax = plt.subplots()
    plot = lightspeed.mpl.plot_series(ax, spec)
    (recording,) = opened
    assert recording.open_readers <= ss.reading.MAX_OPEN_READERS == 64
    for k in (0, 149, 3):
        ax.set_xlim(k, k + 0.009)  # zoomed into one part: its rows are read
        assert list(_rows_drawn(plot)) == list(np.arange(10.0) + 1)
        assert recording.open_readers <= 64


def test_columns_of_one_csv_share_a_handle(tmp_path: Path) -> None:
    (tmp_path / "data.csv").write_text("t,a,b\n" + "".join(f"{i},{i},{-i}\n" for i in range(1000)))
    spec = ss.from_csv(tmp_path / 'data.csv', x='t', columns=[ss.Column('t', 'double', unit='s')]).checked()
    fig, ax = plt.subplots()
    a = lightspeed.mpl.plot_series(ax, spec, "a")
    b = lightspeed.mpl.plot_series(ax, spec, "b")
    fds = lambda: sum(1 for fd in os.listdir("/proc/self/fd")  # noqa: E731
                      if os.path.realpath(f"/proc/self/fd/{fd}") == str(tmp_path / "data.csv"))
    # One handle for each plot's recording: its time and value columns share it.
    assert fds() == 2
    ax.set_xlim(100, 110)
    assert list(_rows_drawn(a)) == list(range(100, 111)) and sorted(_rows_drawn(b)) == list(range(-110, -99))
    a.close()
    b.close()
    assert fds() == 0


# --- lifetime ----------------------------------------------------------------------


def test_the_axes_keeps_the_plot_alive(tmp_path: Path) -> None:
    np.save(tmp_path / "y.npy", np.arange(100_000.0))
    fig, ax = plt.subplots()
    lightspeed.mpl.plot_series(ax, ss.from_npy(tmp_path / "y.npy", step="1 ms"))  # the result dropped
    gc.collect()
    ax.set_xlim(50, 50.01)
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), np.arange(50_000.0, 50_011.0))


def test_close_with_and_the_figure_closing(tmp_path: Path) -> None:
    np.save(tmp_path / "y.npy", np.arange(100_000.0))
    spec = ss.from_npy(tmp_path / "y.npy", step="1 ms")
    fig, ax = plt.subplots()
    with lightspeed.mpl.plot_series(ax, spec) as plot:
        assert not plot.closed
    assert plot.closed and plot.view.closed
    before = list(plot.lines[0].get_xdata())
    ax.set_xlim(50, 50.01)
    assert list(plot.lines[0].get_xdata()) == before  # it no longer follows the zoom

    fig, ax = plt.subplots()
    plot = lightspeed.mpl.plot_series(ax, spec)
    CloseEvent("close_event", fig.canvas)._process()
    assert plot.closed and plot.view.closed
    plot.close()  # again: nothing


def test_the_hook_is_given_the_spec_and_column(tmp_path: Path) -> None:
    calls = []

    class Panel:
        def __lightspeed_plot_series__(self, spec, **options):
            calls.append((spec, options))
            return "mine"

    spec = npy_spec(tmp_path, np.arange(10.0))
    assert lightspeed.mpl.plot_series(Panel(), spec, "y", color="red") == "mine"
    [(given, options)] = calls
    assert given is spec and options["column"] == "y" and options["color"] == "red"
    assert not (tmp_path / "cache").exists()


def test_only_a_recording_spec_is_plotted(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="RecordingSpec"):
        lightspeed.mpl.plot_series(plt.subplots()[1], np.arange(10.0))


# --- files that change -------------------------------------------------------------


def test_an_edited_checked_file_blanks_the_series_and_says_why(tmp_path: Path) -> None:
    np.save(tmp_path / "run.npy", np.zeros(5_000_000, dtype=np.float32))
    spec = ss.from_npy(tmp_path / "run.npy", step="1 ms").checked()
    lightspeed.mpl.plot_series(plt.subplots()[1], spec, cache_folder=tmp_path / "c").close()
    fig, ax = plt.subplots()
    plot = lightspeed.mpl.plot_series(ax, spec, cache_folder=tmp_path / "c")
    edited = np.zeros(5_000_000, dtype=np.float32)
    edited[70_000] = 5.0
    np.save(tmp_path / "run.npy", edited)
    with pytest.raises(ss.SourceChangedError):
        ax.set_xlim(69.99, 70.01)
    assert plot.message == plot.badge.get_text() == (
        "run.npy is not the data this spec was checked against (block 1): restore the file, or make the spec again")
    assert len(plot.lines[0].get_xdata()) == 0 and plot.closed
    ax.set_xlim(0, 1)  # no more drawing, and no error
    assert 5.0 not in np.asarray(plot.lines[0].get_ydata())


def test_an_edited_unchecked_file_says_plot_it_again(tmp_path: Path) -> None:
    np.save(tmp_path / "y.npy", np.zeros(200_000))
    spec = ss.from_npy(tmp_path / "y.npy", step="1 ms")
    fig, ax = plt.subplots()
    plot = lightspeed.mpl.plot_series(ax, spec, indicator=False)
    time.sleep(0.01)
    np.save(tmp_path / "y.npy", np.ones(200_000))
    with pytest.raises(ss.SourceChangedError):
        ax.set_xlim(10.0, 10.1)
    assert plot.badge.get_text() == "y.npy changed on disk: plot it again"  # made, though indicator=False
    assert len(plot.lines[0].get_xdata()) == 0


def test_a_missing_file_raises_at_once(tmp_path: Path) -> None:
    np.save(tmp_path / "y.npy", np.zeros(1000))
    spec = ss.from_npy(tmp_path / "y.npy", step="1 ms")
    lightspeed.mpl.plot_series(plt.subplots()[1], spec).close()
    (tmp_path / "y.npy").unlink()
    with pytest.raises(ss.SourceMissingError):
        lightspeed.mpl.plot_series(plt.subplots()[1], spec)


def test_message_for_a_url_not_downloaded() -> None:
    error = ss.SourceMissingError("gone")
    error.array = ss.Npy(ss.Url("https://data.example.org/run.npy", size_bytes=2_500_000, sha256="0" * 64))
    message = lightspeed.recording.message_for(error)
    assert message.startswith("not downloaded (") and message.endswith(" from data.example.org)")


def test_zoomed_out_a_whole_part_is_drawn_from_its_pyramid(tmp_path: Path, view_of) -> None:
    parts = [(f"p{k}.npy", 5000, {"start": 10 * k}) for k in range(20)]
    view = view_of(_parts_spec(tmp_path, parts), chunk_size=8)
    for piece in view.pieces:
        object.__setattr__(piece, "source", None)  # any read of a value would fail
    frame = view.frame(*view.full_x_range(), width_px=40)
    assert frame.envelope and np.nanmax(frame.y_max) == 5000 and np.nanmin(frame.y_min) == 1


# --- values that might be wrong raise ---------------------------------------------


def test_an_inverted_x_axis_draws(tmp_path: Path) -> None:
    np.save(tmp_path / "y.npy", np.sin(np.arange(200_000) / 100.0))
    fig, ax = plt.subplots()
    plot = lightspeed.mpl.plot_series(ax, ss.from_npy(tmp_path / "y.npy", step="1 s"))
    ax.invert_xaxis()
    fig.canvas.draw()
    ax.set_xlim(100, 0)
    np.testing.assert_array_equal(plot.lines[0].get_xdata(), np.arange(101.0))
    np.testing.assert_array_equal(plot.lines[0].get_ydata(), np.sin(np.arange(101) / 100.0))


def test_bad_options_raise(tmp_path: Path, view_of) -> None:
    spec = npy_spec(tmp_path, np.arange(10.0))
    with pytest.raises(ValueError, match="marker is one of"):
        lightspeed.MissingStyle(marker="star")
    for buckets in (0, -3, 2.5):
        with pytest.raises(ValueError, match="target_buckets"):
            view_of(spec, target_buckets=buckets)
    with pytest.raises(TypeError):
        lightspeed.mpl.plot_series(plt.subplots()[1], spec, missing_marker="circel")


def test_a_closed_view_raises_a_lightspeed_error(tmp_path: Path, view_of) -> None:
    view = view_of(npy_spec(tmp_path, np.arange(10.0)))
    view.close()
    with pytest.raises(ValueError, match="closed"):
        view.frame(0, 9, 100)


def test_a_file_gone_says_it_is_missing(tmp_path: Path) -> None:
    # 70 parts: the first part's reader is closed to keep 64 open, and opened again when it is read.
    spec = _parts_spec(tmp_path, [(f"p{k}.npy", 10, {"start": k}) for k in range(70)])
    fig, ax = plt.subplots()
    plot = lightspeed.mpl.plot_series(ax, spec)
    (tmp_path / "p0.npy").unlink()
    with pytest.raises(ss.SourceMissingError):
        ax.set_xlim(0, 0.009)
    assert plot.message == "p0.npy is missing: restore the file, or plot another spec"
