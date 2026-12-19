"""A recording in parts: one pyramid per part, joined where the parts run on.

See doc/seriessource.md, sections 7.3 (joins) and 13.2.

Each part of a column is a series of its own, with its own pyramid, placed
on x by the part's own x: its own range, start and step. A part whose range
runs straight on from the one before (the same range, from the row after
its last) is drawn joined to it; after a pause there is a break. With
gapOver, a table also breaks wherever two rows are further apart than it,
and joins parts whose first x is within it of the last x before.

Run: uv run python examples/seriessource/03_parts_and_joins.py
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
    for name, rows in (("a.h5", 100_000), ("b.h5", 50_000), ("c.h5", 60_000)):
        with h5py.File(folder / name, "w") as f:
            f["force"] = np.random.default_rng(len(name) + rows).normal(size=rows)

    def part(name, time):
        return ss.Part(arrays={"time": time, "force": ss.Hdf5(folder / name, "/force")})

    spec = ss.RecordingSpec(id="rig", tables=[ss.Table(
        "fast", x="time",
        columns=[ss.Column("time", "double", unit="s"), ss.Column("force", "double", unit="N")],
        parts=[part("a.h5", ss.Range(0, "0.001")),                      # 0 to 99.999 s
               part("b.h5", ss.Range(0, "0.001", start_row=100_000)),   # straight on: 100 s to 149.999 s
               part("c.h5", ss.Range(200, "0.001"))])])                 # after a pause

    built = []
    fig, ax = plt.subplots()
    plot = lightspeed.mpl.plot_series(ax, spec, cache_folder=cache, progress=lambda done, total: built.append((done, total)))
    print(built[-1])                    # (210000, 210000): rows of every part built, one pyramid each
    print(len(plot.view.pieces))        # 3
    print(ax.get_xlim())                # (0.0, 259.999)

    # Nothing is drawn in the pause; a and b are joined, with no break.
    ax.set_xlim(150.5, 199.5)
    print(len(plot.lines[0].get_xdata()))                    # 0
    ax.set_xlim(99.99, 100.01)
    print(np.isnan(plot.lines[0].get_ydata()).any())        # False

    # Trials, each counting "Time (s)" from 0, the second 10 s after the
    # first: counted from a moment each, their times are datetimes. gapOver:
    # a pause of more than 1 s between two rows is a break.
    for n in (1, 2):
        times = [0, 0.5, 1.0, 4.0, 4.5]                      # 3 s without a row: a break
        (folder / f"trial-{n}.csv").write_text("Time (s),Force (N)\n" + "".join(f"{t},{n}\n" for t in times))
    spec = ss.RecordingSpec(id="trials", tables=[ss.Table(
        "t", x="time", gap_over="1 s",
        columns=[ss.Column("time", "datetime"), ss.Column("force", "double")],
        parts=[ss.Part(arrays={"time": ss.Csv(folder / f"trial-{n}.csv", "Time (s)", unit="s", origin=origin),
                               "force": ss.Csv(folder / f"trial-{n}.csv", "Force (N)")})
               for n, origin in ((1, "2026-12-18T09:00:00Z"), (2, "2026-12-18T09:00:10Z"))])])
    fig, ax = plt.subplots()
    plot = lightspeed.mpl.plot_series(ax, spec, "force", cache_folder=cache)
    x, y = plot.lines[0].get_xdata(), plot.lines[0].get_ydata()
    seconds = (x[np.isnan(y)] - x[0]) * 86400
    print(seconds.round(3))             # [ 2.5   7.25 12.5 ]: the gaps, and the trials' break

    plt.close("all")
