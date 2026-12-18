"""Where each row goes on x comes from the spec's index.

See doc/seriessource.md, sections 7.2 and 13.2 (x for each index).

- A start that is an elapsed time ("0 s", "0 us") is a stopwatch: x is
  plain numbers in the start's unit.
- A start that is a moment is a clock: x is days since 1970, UTC, as
  matplotlib's dates are, and the axis gets date ticks.
- regularInt, regularFloat and irregularArray of numbers draw their values;
  no index at all draws the row's position.

Each Axes takes one kind of x, the first drawn on it: a series of another
kind on it (or on Axes sharing its x) raises, naming both.

Run: uv run python examples/seriessource/02_x_from_the_index.py
"""

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

import lightspeed
import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    cache = folder / "cache"
    np.save(folder / "y.npy", np.cos(np.arange(10_000) / 50))

    # A stopwatch in microseconds: x counts microseconds.
    spec = ss.from_npy(folder / "y.npy", step="2500 us", start="0 us")
    print(lightspeed.axis_kind(spec.tables[0].index))       # elapsed us
    fig, ax = plt.subplots()
    lightspeed.plot_series(ax, spec, cache_dir=cache)
    print(ax.get_xlim())                                     # (0.0, 24997500.0)

    # A clock: x is a matplotlib date. Time is not in the pyramid, so the
    # pyramid above is used again; nothing is built.
    built = []
    spec = ss.from_npy(folder / "y.npy", step="1 s", start="2026-12-18T09:00:00Z")
    print(lightspeed.axis_kind(spec.tables[0].index))       # utc
    fig, ax = plt.subplots()
    lightspeed.plot_series(ax, spec, cache_dir=cache, progress=lambda done, total: built.append(done))
    print(mdates.num2date(ax.get_xlim()[0]), built)         # 2026-12-18 09:00:00+00:00 []

    # Another kind of x on the same Axes raises.
    try:
        lightspeed.plot_series(ax, ss.from_npy(folder / "y.npy", step="1 s"), cache_dir=cache)
    except ValueError as error:
        print("raised:", error)  # these Axes show utc x; this series' x is elapsed s

    # Times from a column of date-times: x is again a date, now irregular.
    (folder / "log.csv").write_text("time,value\n2026-12-18T09:00:00Z,1\n2026-12-18T09:00:00.5Z,4\n"
                                    "2026-12-18T09:00:03Z,2\n")
    spec = ss.from_csv(folder / "log.csv", time="time", types={"time": "datetime"})
    lightspeed.plot_series(ax, spec, cache_dir=cache)         # utc too: it may share these Axes
    print(mdates.num2date(ax.get_xlim()[1]))                 # 2026-12-18 11:46:39+00:00 (both series)

    # Plain numbers: regularInt, and no index (the row's position).
    print(lightspeed.axis_kind(ss.RegularInt(start=10, step=2)))   # number
    spec = ss.from_npy(folder / "y.npy")                     # neither step= nor time=: the position
    fig, ax = plt.subplots()
    lightspeed.plot_series(ax, spec, cache_dir=cache)
    print(ax.get_xlim())                                     # (0.0, 9999.0)

    plt.close("all")
