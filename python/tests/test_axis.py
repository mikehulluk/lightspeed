"""lightspeed.axis: where each row goes on x, checked against seriessource's own periods and the zone database."""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
import seriessource as ss
from conftest import irregular_spec
from seriessource.ranges import Period, parse_period

import lightspeed
import lightspeed.mpl
from lightspeed import axis

_EPOCH = datetime.date(1970, 1, 1).toordinal()


def _reference_days(periods: list[Period], anchor: str) -> list[int]:
    """Row by row, as seriessource's Period says."""
    out = []
    for period in periods:
        start = period.first_day().toordinal() - _EPOCH
        end = (period + 1).first_day().toordinal() - _EPOCH
        out.append({"periodStart": start, "periodEnd": end, "periodMidpoint": (start + end) // 2}[anchor])
    return out


def _part(tmp_path: Path, column: ss.Column, x: Any, rows: int) -> tuple[ss.RecordingSpec, Any]:
    """A one-part spec of `v` on x column `column`, its array `x` (a Range,
    or values saved to a file)."""
    np.save(tmp_path / "v.npy", np.zeros(rows))
    if not isinstance(x, ss.Range):
        if np.asarray(x).dtype == object:
            (tmp_path / "x.csv").write_text("x\n" + "".join(f"{value}\n" for value in x))
            x = ss.Csv(tmp_path / "x.csv", "x")
        else:
            np.save(tmp_path / "x.npy", np.asarray(x))
            x = ss.Npy(tmp_path / "x.npy")
    spec = ss.RecordingSpec(id="r", tables=[ss.Table(
        "t", columns=[column, ss.Column("v", "double")], parts=[ss.Part({column.name: x, "v": ss.Npy(tmp_path / "v.npy")})],
        x=column.name)])
    return spec


def _stored(spec: ss.RecordingSpec, start: int, stop: int) -> list[int]:
    with spec.open() as recording:
        part = next(recording.tables["t"].parts())
        return axis.stored_x(spec.tables[0], part.x, start, stop).tolist()


@pytest.mark.parametrize("anchor", ["periodStart", "periodEnd", "periodMidpoint"])
@pytest.mark.parametrize("first, step", [("2019-12-30", 3), ("2015-W50", 1), ("1999-11", 2), ("2023-Q3", 1),
                                         ("1996", 1)])
def test_calendar_periods_without_a_loop_match_seriessources(tmp_path: Path, first: str, step: int,
                                                             anchor: str) -> None:
    start = parse_period(first, "first")
    periods = [Period(start.kind, start.ordinal + row * step) for row in range(400)]
    expected = _reference_days(periods, anchor)
    column = ss.Column("p", "calendarPeriod", render_anchor=anchor)
    spec = _part(tmp_path, column, ss.Range(first, f"{step} {start.kind}"), 400)
    assert _stored(spec, 0, 400) == expected
    assert _stored(spec, 150, 170) == expected[150:170]
    # The same periods as calendarPeriod text in a column.
    text = _part(tmp_path, column, np.array([str(period) for period in periods], dtype=object), 400)
    assert _stored(text, 0, 400) == expected
    # And as dates, each the first day of its period.
    if start.kind != "week":
        dates = np.array([period.first_day() for period in periods], dtype="datetime64[D]")
        (tmp_path / "x.csv").write_text("x\n" + "".join(f"{d}\n" for d in dates.astype(str)))
        np.save(tmp_path / "v.npy", np.zeros(400))
        unit = ss.Column("d", "date", unit=start.kind, render_anchor=anchor)
        spec = ss.RecordingSpec(id="r", tables=[ss.Table(
            "t", columns=[unit, ss.Column("v", "double")],
            parts=[ss.Part({"d": ss.Csv(tmp_path / "x.csv", "x"), "v": ss.Npy(tmp_path / "v.npy")})], x="d")])
        assert _stored(spec, 0, 400) == expected


def test_iso_weeks_at_the_ends_of_years() -> None:
    weeks = ["2015-W53", "2016-W01", "2020-W53", "2021-W01", "2024-W01", "2025-W01", "2026-W53"]
    _, ordinals = axis._parse_periods(np.array(weeks, dtype=object))
    assert ordinals.tolist() == [parse_period(w, "w").ordinal for w in weeks]


@pytest.mark.parametrize("zone", ["Europe/London", "America/Sao_Paulo", "Australia/Lord_Howe", "Asia/Tokyo", "UTC"])
def test_local_days_to_utc_without_a_loop_over_days(zone: str) -> None:
    import zoneinfo

    tz = zoneinfo.ZoneInfo(zone)
    days = np.arange(8000, 8000 + 3 * 365, dtype=np.float64)  # 1991 to 1994, every day
    days = np.concatenate([days, days[::17] + 0.25])
    expected = [day - (datetime.datetime(1970, 1, 1) + datetime.timedelta(days=int(np.floor(day))))
                .replace(tzinfo=tz).utcoffset().total_seconds() / 86400 for day in days]
    np.testing.assert_array_equal(axis.local_days_to_utc(days, zone), expected)
    np.testing.assert_array_equal(axis.local_days_to_utc(days[:3], zone), expected[:3])  # day by day
    assert np.isnan(axis.local_days_to_utc(np.array([np.nan]), zone)[0])


def _rows_drawn_x(plot) -> np.ndarray:
    x, y = np.asarray(plot.lines[0].get_xdata()), np.asarray(plot.lines[0].get_ydata())
    return x[~np.isnan(y)]


def test_axis_x_is_where_plots_put_each_row(tmp_path: Path) -> None:
    (tmp_path / "daily.csv").write_text("value\n" + "".join(f"{i}\n" for i in range(40)))
    cases = [
        ss.from_csv(tmp_path / "daily.csv", x_step="1 day", x_start="2024-03-20", time_zone="Europe/London"),
        ss.from_csv(tmp_path / "daily.csv", x_step="1 week", x_start="2024-W10"),
        ss.from_csv(tmp_path / "daily.csv", x_step="250 ms", x_start="2024-03-20T10:00:00Z"),
        ss.from_csv(tmp_path / "daily.csv", x_step="250 ms", x_start="3 s"),
        ss.from_csv(tmp_path / "daily.csv"),
    ]
    for spec in cases:
        plot = lightspeed.mpl.plot_series(plt.subplots(figsize=(12, 3))[1], spec)
        with spec.open() as recording:
            part = next(recording.tables[spec.tables[0].name].parts())
            x = lightspeed.axis_x(part)
            np.testing.assert_array_equal(lightspeed.axis_x(part, 3, 7), x[3:7])
        np.testing.assert_array_equal(_rows_drawn_x(plot), x)
        plt.close("all")


def test_axis_x_of_a_stored_column(tmp_path: Path) -> None:
    times = np.array([0.0, 0.5, 1.0, 4.0])
    for column in (ss.Column("t", "double", unit="ms"), ss.Column("t", "double", unit="Hz")):
        with _part(tmp_path, column, times, 4).open() as recording:
            np.testing.assert_array_equal(axis.axis_x(next(recording.tables["t"].parts())), times)
    # Numbers counted from a moment are datetimes.
    spec = ss.RecordingSpec(id="r", tables=[ss.Table(
        "t", columns=[ss.Column("t", "datetime"), ss.Column("v", "double")],
        parts=[ss.Part({"t": ss.Npy(tmp_path / "s.npy", unit="h", origin="2024-01-01T00:00:00Z"),
                  "v": ss.Npy(tmp_path / "v.npy")})], x="t")])
    np.save(tmp_path / "s.npy", np.array([0.0, 6.0]))
    np.save(tmp_path / "v.npy", np.zeros(2))
    with spec.open() as recording:
        np.testing.assert_array_equal(axis.axis_x(next(recording.tables["t"].parts())), [19723.0, 19723.25])


def test_each_part_is_placed_by_its_own_range(tmp_path: Path) -> None:
    np.save(tmp_path / "y.npy", np.arange(4.0))
    parts = [ss.Part({"t": ss.Range("60", "0.25"), "y": ss.Npy(tmp_path / "y.npy")}),
             ss.Part({"t": ss.Range("70", "1/3"), "y": ss.Npy(tmp_path / "y.npy")})]
    spec = ss.RecordingSpec(id="r", tables=[ss.Table(
        "t", columns=[ss.Column("t", "double", unit="s"), ss.Column("y", "double")], parts=parts, x="t")])
    assert ss.axis_kind(spec.tables[0]) == "elapsed s"
    plot = lightspeed.mpl.plot_series(plt.subplots()[1], spec, "y")
    np.testing.assert_array_equal(_rows_drawn_x(plot)[:4], [60.0, 60.25, 60.5, 60.75])
    np.testing.assert_allclose(_rows_drawn_x(plot)[4:], [70, 70 + 1 / 3, 70 + 2 / 3, 71], rtol=0, atol=1e-12)
    plt.close("all")


@pytest.mark.parametrize("unit, anchor, expected", [
    ("month", "periodEnd", ["2024-02-01", "2024-05-01", "2024-08-01"]),
    ("month", "periodMidpoint", ["2024-01-16", "2024-04-16", "2024-07-16"]),
    ("quarter", "periodEnd", ["2024-04-01", "2024-07-01", "2024-10-01"]),
    ("quarter", "periodMidpoint", ["2024-02-15", "2024-05-16", "2024-08-16"]),
    ("day", "periodEnd", ["2024-01-02", "2024-04-02", "2024-07-02"]),
])
def test_a_column_of_dates_starting_periods(tmp_path: Path, unit: str, anchor: str, expected: list[str]) -> None:
    import matplotlib.dates as mdates

    (tmp_path / "m.csv").write_text("d,v\n2024-01-01,1\n2024-04-01,2\n2024-07-01,3\n")
    spec = ss.RecordingSpec(id="m", tables=[ss.Table(
        "t", columns=[ss.Column("d", "date", unit=unit, render_anchor=anchor), ss.Column("v", "double")],
        parts=[ss.Part(arrays={c: ss.Csv(tmp_path / "m.csv", c) for c in "dv"})], x="d")])
    plot = lightspeed.mpl.plot_series(plt.subplots()[1], spec, "v")
    assert [mdates.num2date(x).date().isoformat() for x in _rows_drawn_x(plot)] == expected
    plt.close("all")


def test_an_irregular_series_from_its_cached_levels(tmp_path: Path, view_of) -> None:
    rng = np.random.default_rng(3)
    x = np.cumsum(rng.uniform(0.1, 2.0, 50_000))
    y = rng.normal(size=50_000)
    view = view_of(irregular_spec(tmp_path, x, y), "y", chunk_size=16)
    for a, b, width in [(x[0], x[-1], 100), (x[1234] + 0.01, x[40_000] - 0.01, 300), (x[7], x[9000], 37)]:
        result = view.frame(a, b, width_px=width).result
        assert result.level >= 0
        inside = (x >= a) & (x <= b)
        assert result.x_lo[0] <= x[inside][0] and result.x_hi[-1] >= x[inside][-1]
        # Each bucket is exactly its samples: from the first to the last, their extremes.
        for lo, hi, low, high, at in zip(result.x_lo, result.x_hi, result.y_min, result.y_max, result.x):
            mine = (x >= lo) & (x <= hi)
            assert (x[mine][0], x[mine][-1]) == (lo, hi) and at == (lo + hi) / 2
            assert (low, high) == (y[mine].min(), y[mine].max())


def test_the_key_holds_only_what_shapes_the_stored_coordinates(tmp_path: Path) -> None:
    np.save(tmp_path / "t.npy", np.arange(100.0))
    np.save(tmp_path / "y.npy", np.ones(100))

    def spec(x_name="t", unit="s", x=None, **table) -> ss.RecordingSpec:
        x = x or ss.Npy(tmp_path / "t.npy")
        return ss.RecordingSpec(id="a", tables=[ss.Table(
            "t", columns=[ss.Column(x_name, "double", unit=unit), ss.Column("y", "double")],
            parts=[ss.Part(arrays={x_name: x, "y": ss.Npy(tmp_path / "y.npy")})], x=x_name, **table)])

    key = lightspeed.pyramid_keys(spec(), "y")
    assert lightspeed.pyramid_keys(spec(gap_over="5"), "y") == key
    assert lightspeed.pyramid_keys(spec(x_name="time"), "y") == key
    assert lightspeed.pyramid_keys(spec(unit="ms"), "y") == key
    assert lightspeed.pyramid_keys(spec(unit="Hz"), "y") == key  # the same values stored
    np.save(tmp_path / "u.npy", np.arange(100.0) * 2)
    assert lightspeed.pyramid_keys(spec(x=ss.Npy(tmp_path / "u.npy")), "y") != key

    # A range of numbers or moments stores no coordinates: it is placed, so
    # its start and step are not in the key.
    ranged = lightspeed.pyramid_keys(spec(x=ss.Range(0, 1)), "y")
    assert ranged != key
    assert lightspeed.pyramid_keys(spec(x=ss.Range(10, "0.5")), "y") == ranged
    assert lightspeed.pyramid_keys(spec(x=ss.Range(0, 1, start_row=50)), "y") == ranged
    (tmp_path / "d.csv").write_text("v\n" + "".join(f"{i}\n" for i in range(10)))
    moments = lightspeed.pyramid_keys(ss.from_csv(tmp_path / "d.csv", x_step="1 s", x_start="2024-01-01T00:00:00Z"))
    assert lightspeed.pyramid_keys(ss.from_csv(tmp_path / "d.csv", x_step="2 ms", x_start="2025-01-01T00:00:00Z")) \
        == moments == lightspeed.pyramid_keys(ss.from_csv(tmp_path / "d.csv", x_step="1 s"))

    def calendar(**x) -> list[str]:
        return lightspeed.pyramid_keys(ss.from_csv(tmp_path / "d.csv", **x))

    london = calendar(x_step="1 day", x_start="2024-03-30", time_zone="Europe/London")
    assert calendar(x_step="1 day", x_start="2024-03-30", time_zone="Asia/Tokyo") == london
    assert calendar(x_step="1 day", x_start="2024-03-31", time_zone="Asia/Tokyo") != london
    assert calendar(x_step="2 day", x_start="2024-03-30", time_zone="Asia/Tokyo") != london
