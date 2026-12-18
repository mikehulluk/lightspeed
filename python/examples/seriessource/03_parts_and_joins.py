"""A recording in parts: one pyramid per part, joined where the parts run on.

See doc/seriessource.md, sections 7.3 (joins) and 13.2.

Each part of a column is a series of its own, with its own pyramid, placed
on x by the part's own time. A part that runs straight on from the one
before (its first row one step after the other's last) is drawn joined to
it; after a pause there is a break. With gapOver, an irregular index also
breaks wherever two rows are further apart than it.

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
import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    cache = folder / "cache"
    for name, rows in (("a.h5", 100_000), ("b.h5", 50_000), ("c.h5", 60_000)):
        with h5py.File(folder / name, "w") as f:
            f["force"] = np.random.default_rng(len(name) + rows).normal(size=rows)

    def part(name, **where):
        return ss.Part(arrays={"force": ss.Hdf5(folder / name, "/force")}, **where)

    spec = ss.RecordingSpec(id="rig", tables=[ss.Table(
        "fast", index=ss.RegularTime(start="0 s", step="1 ms"),
        columns=[ss.Column("force", "double", unit="N")],
        parts=[part("a.h5"),                           # 0 to 99.999 s
               part("b.h5", start_row=100_000),        # straight on: 100 s to 149.999 s
               part("c.h5", start="200 s")])])         # after a pause

    built = []
    fig, ax = plt.subplots()
    plot = lightspeed.plot_series(ax, spec, cache_dir=cache, progress=lambda done, total: built.append((done, total)))
    print(built[-1])                    # (210000, 210000): rows of every part built, one pyramid each
    print(len(plot.view.pieces))        # 3
    print(ax.get_xlim())                # (0.0, 259.999)

    # Nothing is drawn in the pause; a and b are joined, with no break.
    ax.set_xlim(150.5, 199.5)
    print(len(plot.lines[0].get_xdata()))                    # 0
    ax.set_xlim(99.99, 100.01)
    print(np.isnan(plot.lines[0].get_ydata()).any())        # False

    # Trials, each counting "Time (s)" from 0 with a start of its own, and
    # gapOver: a pause of more than 1 s between two rows is a break.
    for n, start in ((1, 0), (2, 10)):
        times = [0, 0.5, 1.0, 4.0, 4.5]                      # 3 s without a row: a break
        (folder / f"trial-{n}.csv").write_text("Time (s),Force (N)\n" + "".join(f"{t},{n}\n" for t in times))
    spec = ss.RecordingSpec(id="trials", tables=[ss.Table(
        "t", index=ss.IrregularTime(column="time", unit="s", gap_over="1 s"),
        columns=[ss.Column("time", "double"), ss.Column("force", "double")],
        parts=[ss.Part(arrays={"time": ss.CsvColumn(folder / f"trial-{n}.csv", "Time (s)"),
                               "force": ss.CsvColumn(folder / f"trial-{n}.csv", "Force (N)")},
                       start=f"{start} s") for n, start in ((1, 0), (2, 10))])])
    fig, ax = plt.subplots()
    plot = lightspeed.plot_series(ax, spec, "force", cache_dir=cache)
    x, y = plot.lines[0].get_xdata(), plot.lines[0].get_ydata()
    print(x[np.isnan(y)])               # [ 2.5   7.25 12.5 ]: the gaps, and the trials' break

    plt.close("all")
