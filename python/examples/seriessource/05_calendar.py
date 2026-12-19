"""Readings for a whole day or month, on a calendar x column.

See doc/seriessource.md, section 7.2, and python/README.md (x for each x column).

A calendar x column (date or calendarPeriod) draws each reading on the day
its renderAnchor names (the period's start, by default). Without a time zone it is only dates: the axis
shows dates. With one, a day runs from local midnight, so the axis is UTC.

Run: uv run python examples/seriessource/05_calendar.py
"""

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

import lightspeed
import lightspeed.mpl
import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    cache = folder / "cache"
    (folder / "monthly.csv").write_text("month,rain (mm)\n2024-01,81.2\n2024-02,60.4\n2024-03,55.0\n")
    (folder / "daily.csv").write_text("value\n" + "".join(f"{i % 5}\n" for i in range(60)))

    # A column of periods: each month drawn at its first day.
    spec = ss.from_csv(folder / "monthly.csv", x="month", columns=[ss.Column("month", "calendarPeriod")])
    print(ss.axis_kind(spec.tables[0]))            # dates
    fig, ax = plt.subplots()
    plot = lightspeed.mpl.plot_series(ax, spec, cache_folder=cache)
    print([mdates.num2date(x).date().isoformat() for x in plot.lines[0].get_xdata()])
    # ['2024-01-01', '2024-02-01', '2024-03-01']

    # Evenly spaced days, in London: x is the UTC moment each local day begins.
    spec = ss.from_csv(folder / "daily.csv", step="1 day", start="2024-03-30", time_zone="Europe/London")
    print(ss.axis_kind(spec.tables[0]))            # utc
    fig, ax = plt.subplots()
    plot = lightspeed.mpl.plot_series(ax, spec, cache_folder=cache)
    for x in plot.lines[0].get_xdata()[:3]:
        print(mdates.num2date(x))
    # 2024-03-30 00:00:00+00:00
    # 2024-03-31 00:00:00+00:00
    # 2024-03-31 23:00:00+00:00     (clocks went forward: local midnight is 23:00 UTC)

    plt.close("all")
