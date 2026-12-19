"""Plot a recording: plot_series(ax, spec, column).

See doc/seriessource.md, section 13.2.

A seriessource RecordingSpec says where the data is and when each row
happened. plot_series builds a pyramid for each part of the column the
first time, and then draws only what the view needs: a min/max envelope
zoomed out, the raw samples zoomed in. Nothing is converted or copied.

Run: uv run python examples/seriessource/01_plot_a_recording.py
"""

import tempfile
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import lightspeed
import lightspeed.mpl
import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    cache = folder / "cache"
    with h5py.File(folder / "run.h5", "w") as f:
        f["force"] = np.sin(np.arange(1_000_000) / 1000)
    (folder / "trial.csv").write_text(
        "Time (s),Position (mm),Force (N)\n" + "".join(f"{i / 100},{i},{i % 7}\n" for i in range(500)))

    # One column, a sample every 1 ms: the helper adds an x column of elapsed
    # seconds, a range, so x is seconds.
    spec = ss.from_hdf5(folder / "run.h5", "/force", step="1 ms")
    fig, ax = plt.subplots()
    plot = lightspeed.mpl.plot_series(ax, spec, cache_folder=cache)
    print(ax.get_xlim())                         # (0.0, 999.999)
    print(plot.badge.get_text())                 # min/max · ~1,024 samples/bucket

    # Zoomed in, the raw samples are read: only the rows in view.
    ax.set_xlim(10.0, 10.2)
    print(plot.lines[0].get_xdata()[:3])         # [10.    10.001 10.002]
    print(plot.badge.get_text())                 # raw · 201 samples

    # A CSV with a time column. That column is the table's x, so two columns
    # are left, and one must be named.
    spec = ss.from_csv(folder / "trial.csv", x="Time (s)", columns=[ss.Column("Time (s)", "double", unit="s")])
    fig, ax = plt.subplots()
    try:
        lightspeed.mpl.plot_series(ax, spec, cache_folder=cache)
    except ValueError as error:
        print("raised:", error)  # trial has more than one column to plot: name one with column= ('Position (mm)', 'Force (N)')
    lightspeed.mpl.plot_series(ax, spec, "Force (N)", cache_folder=cache)
    print(ax.get_xlim())                         # (0.0, 4.99)

    try:
        lightspeed.mpl.plot_series(ax, spec, "Force", cache_folder=cache)
    except ValueError as error:
        print("raised:", error)  # trial has no column 'Force'; its columns are 'Time (s)', 'Position (mm)', 'Force (N)'

    plt.close("all")
