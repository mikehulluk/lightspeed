"""lightspeed.axis: where each row goes on x, checked against seriessource's own periods and the zone database."""

from __future__ import annotations

import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import seriessource as ss
from conftest import irregular_spec
from seriessource.timeindex import Period, PartIndex, parse_period

import lightspeed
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


@pytest.mark.parametrize("anchor", ["periodStart", "periodEnd", "periodMidpoint"])
@pytest.mark.parametrize("first, step", [("2019-12-30", 3), ("2015-W50", 1), ("1999-11", 2), ("2023-Q3", 1),
                                         ("1996", 1)])
def test_calendar_periods_without_a_loop_match_seriessources(first: str, step: int, anchor: str) -> None:
    start = parse_period(first, "first")
    periods = [Period(start.kind, start.ordinal + row * step) for row in range(400)]
    expected = _reference_days(periods, anchor)
    index = ss.RegularCalendar(start=first, step=f"{step} {start.kind}", render_anchor=anchor)
    at = PartIndex("regularCalendar", first=first, step=step)
    assert axis.stored_x(index, at, 0, 400, None).tolist() == expected
    assert axis.stored_x(index, at, 150, 170, None).tolist() == expected[150:170]
    # The same periods as calendarPeriod text in a column.
    column = np.array([str(period) for period in periods], dtype=object)
    text = ss.IrregularCalendar(column="p", render_anchor=anchor)
    assert axis.stored_x(text, PartIndex("irregularCalendar"), 0, 400, column).tolist() == expected
    # And as dates, each the first day of its period.
    if start.kind != "week":
        dates = np.array([period.first_day() for period in periods], dtype="datetime64[D]")
        unit = ss.IrregularCalendar(column="d", unit=start.kind, render_anchor=anchor)
        assert axis.stored_x(unit, PartIndex("irregularCalendar"), 0, 400, dates).tolist() == expected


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
        ss.from_csv(tmp_path / "daily.csv", step="1 day", start="2024-03-20", time_zone="Europe/London"),
        ss.from_csv(tmp_path / "daily.csv", step="1 week", start="2024-W10"),
        ss.from_csv(tmp_path / "daily.csv", step="250 ms", start="2024-03-20T10:00:00Z"),
        ss.from_csv(tmp_path / "daily.csv", step="250 ms", start="3 s"),
    ]
    for spec in cases:
        plot = lightspeed.plot_series(plt.subplots(figsize=(12, 3))[1], spec)
        with spec.open() as recording:
            part = next(recording.table(spec.tables[0].name).parts())
            x = lightspeed.axis_x(spec.tables[0].index, part.index, part.row_count)
        np.testing.assert_array_equal(_rows_drawn_x(plot), x)
        plt.close("all")


def test_axis_x_of_a_column(tmp_path: Path) -> None:
    times = np.array([0.0, 0.5, 1.0, 4.0])
    index = ss.IrregularTime(column="t", unit="ms", start="0 s")
    np.testing.assert_array_equal(axis.axis_x(index, PartIndex("irregularTime", start=10, unit="ms"), 4, times),
                                  10 + times / 1000)
    np.testing.assert_array_equal(axis.axis_x(ss.IrregularArray(column="x"), PartIndex("irregularArray"), 4, times),
                                  times)
    moments = np.array(["2024-01-01T00:00", "2024-01-01T06:00"], dtype="datetime64[s]")
    np.testing.assert_array_equal(axis.axis_x(ss.IrregularTime(column="t"), PartIndex("irregularTime"), 2, moments),
                                  [19723.0, 19723.25])
    with pytest.raises(ValueError, match="takes its column"):
        axis.axis_x(index, PartIndex("irregularTime", start=0, unit="ms"), 4)
    with pytest.raises(ValueError, match="4 rows were given 3"):
        axis.axis_x(index, PartIndex("irregularTime", start=0, unit="ms"), 4, times[:3])


def test_irregular_time_with_a_unit_is_placed_from_its_part_start(tmp_path: Path) -> None:
    np.save(tmp_path / "t.npy", np.array([0.0, 250.0, 500.0, 4000.0]))
    np.save(tmp_path / "y.npy", np.arange(4.0))
    spec = ss.RecordingSpec(id="r", tables=[ss.Table(
        "t", ss.IrregularTime(column="t", unit="ms", start="0 s"), [ss.Column("t", "double"), ss.Column("y", "double")],
        [ss.Part(arrays={"t": ss.Npy(tmp_path / "t.npy"), "y": ss.Npy(tmp_path / "y.npy")}, start="60 s")])])
    assert lightspeed.axis_kind(spec.tables[0].index) == "elapsed s"
    plot = lightspeed.plot_series(plt.subplots()[1], spec, "y")
    np.testing.assert_array_equal(_rows_drawn_x(plot), [60.0, 60.25, 60.5, 64.0])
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
        "t", ss.IrregularCalendar(column="d", unit=unit, render_anchor=anchor),
        [ss.Column("d", "date"), ss.Column("v", "double")],
        [ss.Part(arrays={c: ss.CsvColumn(tmp_path / "m.csv", c) for c in "dv"})])])
    plot = lightspeed.plot_series(plt.subplots()[1], spec, "v")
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

    def spec(index=None, start=None, x_name="t", **table) -> ss.RecordingSpec:
        index = index or ss.IrregularTime(column=x_name, unit="s")
        return ss.RecordingSpec(id="a", tables=[ss.Table("t", index, [ss.Column(x_name, "double"),
                                                                       ss.Column("y", "double")],
            [ss.Part(arrays={x_name: ss.Npy(tmp_path / "t.npy"), "y": ss.Npy(tmp_path / "y.npy")}, start=start)])])

    key = lightspeed.pyramid_keys(spec(), "y")
    assert lightspeed.pyramid_keys(spec(ss.IrregularTime(column="t", unit="s", gap_over="5 s")), "y") == key
    assert lightspeed.pyramid_keys(spec(ss.IrregularTime(column="t", unit="s", start="2020-01-01T00:00:00Z")), "y") == key
    assert lightspeed.pyramid_keys(spec(start="10 s"), "y") == key
    assert lightspeed.pyramid_keys(spec(x_name="time"), "y") == key
    assert lightspeed.pyramid_keys(spec(ss.IrregularArray(column="t")), "y") == key  # the same values stored
    assert lightspeed.pyramid_keys(spec(ss.IrregularTime(column="t", unit="ms")), "y") == key

    (tmp_path / "d.csv").write_text("v\n" + "".join(f"{i}\n" for i in range(10)))

    def calendar(**index) -> list[str]:
        return lightspeed.pyramid_keys(ss.from_csv(tmp_path / "d.csv", **index))

    london = calendar(step="1 day", start="2024-03-30", time_zone="Europe/London")
    assert calendar(step="1 day", start="2024-03-30", time_zone="Asia/Tokyo") == london
    assert calendar(step="1 day", start="2024-03-31", time_zone="Asia/Tokyo") != london
    assert calendar(step="2 day", start="2024-03-30", time_zone="Asia/Tokyo") != london
