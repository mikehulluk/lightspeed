"""Where each row goes on x comes from the table's x column.

See doc/seriessource.md, section 7.2, and python/README.md (x for each x column).

- Numbers in a time unit ("s", "us") are a stopwatch: x is plain numbers in
  the column's unit.
- Datetimes are a clock: x is days since 1970, UTC, as matplotlib's dates
  are, and the axis gets date ticks.
- Other numbers draw their values; a table with no x draws the row's
  position.

Each Axes takes one kind of x, the first drawn on it: a series of another
kind on it (or on Axes sharing its x) raises, naming both.

Run: uv run python examples/seriessource/02_x_column.py
"""

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

import lightspeed
import lightspeed.mpl
import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    cache = folder / "cache"
    np.save(folder / "y.npy", np.cos(np.arange(10_000) / 50))

    # A stopwatch in microseconds: x counts microseconds.
    spec = ss.from_npy(folder / "y.npy", step="2500 us", start="0 us")
    print(spec.tables[0].columns["time"])                    # Column('time', 'double', unit='us')
    print(ss.axis_kind(spec.tables[0]))              # elapsed us
    fig, ax = plt.subplots()
    lightspeed.mpl.plot_series(ax, spec, cache_folder=cache)
    print(ax.get_xlim())                                     # (0.0, 24997500.0)

    # A clock: x is a matplotlib date. A range of times is placed, not
    # stored in the pyramid, so the pyramid above is used again; nothing is
    # built.
    built = []
    spec = ss.from_npy(folder / "y.npy", step="1 s", start="2026-12-18T09:00:00Z")
    print(ss.axis_kind(spec.tables[0]))              # utc
    fig, ax = plt.subplots()
    lightspeed.mpl.plot_series(ax, spec, cache_folder=cache, progress=lambda done, total: built.append(done))
    print(mdates.num2date(ax.get_xlim()[0]), built)         # 2026-12-18 09:00:00+00:00 []

    # Another kind of x on the same Axes raises.
    try:
        lightspeed.mpl.plot_series(ax, ss.from_npy(folder / "y.npy", step="1 s"), cache_folder=cache)
    except ValueError as error:
        print("raised:", error)  # these Axes show utc x; this series' x is elapsed s

    # Times from a column of date-times: x is again a date, now irregular.
    (folder / "log.csv").write_text("time,value\n2026-12-18T09:00:00Z,1\n2026-12-18T09:00:00.5Z,4\n"
                                    "2026-12-18T09:00:03Z,2\n")
    spec = ss.from_csv(folder / "log.csv", x="time", columns=[ss.Column("time", "datetime")])
    lightspeed.mpl.plot_series(ax, spec, cache_folder=cache)         # utc too: it may share these Axes
    print(mdates.num2date(ax.get_xlim()[1]))                 # 2026-12-18 11:46:39+00:00 (both series)

    # Plain numbers: a column in another unit, and no x (the row's position).
    np.save(folder / "hz.npy", np.linspace(0, 500, 10_000))
    spectrum = ss.RecordingSpec(id="psd", tables=[ss.Table(
        "psd", x="frequency", columns=[ss.Column("frequency", "double", unit="Hz"), ss.Column("power", "double")],
        parts=[ss.Part(arrays={"frequency": ss.Npy(folder / "hz.npy"), "power": ss.Npy(folder / "y.npy")})])])
    print(ss.axis_kind(spectrum.tables[0]))          # number
    spec = ss.from_npy(folder / "y.npy")                     # neither step= nor x=: the position
    fig, ax = plt.subplots()
    lightspeed.mpl.plot_series(ax, spec, cache_folder=cache)
    print(ax.get_xlim())                                     # (0.0, 9999.0)

    plt.close("all")
