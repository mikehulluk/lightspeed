"""When a file changes under a plot: a badge says what to do.

See doc/seriessource.md, sections 6 and 13.2 (errors while drawing).

On a cache hit plot_series opens every array (no values are read), so a
file that is missing or too short raises at once. An edit in place is found
when the edited rows are first read, by zooming in: the series is blanked,
its badge says what will fix it, and the error is raised into matplotlib's
callback handler. No changed value is ever drawn.

Run: uv run python examples/seriessource/07_files_change.py
"""

import tempfile
import time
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
    with h5py.File(folder / "run.h5", "w") as f:
        f["force"] = np.zeros(200_000)
    np.save(folder / "y.npy", np.zeros(200_000))

    # Checked, then edited in block 1 (rows 65,536 to 131,071).
    checked = ss.from_hdf5(folder / "run.h5", "/force", step="1 ms").checked()
    fig, ax = plt.subplots()
    plot = lightspeed.plot_series(ax, checked, cache_dir=cache)
    with h5py.File(folder / "run.h5", "a") as f:
        f["force"][70_000] = 5.0
    try:
        ax.set_xlim(69.99, 70.01)            # zoomed in: block 1 is read, and does not match
    except ss.SourceChangedError:
        pass
    print(plot.message)
    # run.h5 is not the data this spec was checked against (block 1): restore the file, or make the spec again
    print(len(plot.lines[0].get_xdata()))   # 0: blanked, and it draws nothing more

    # Unchecked, then edited.
    unchecked = ss.from_npy(folder / "y.npy", step="1 ms")
    fig, ax = plt.subplots()
    plot = lightspeed.plot_series(ax, unchecked, cache_dir=cache)
    time.sleep(0.01)
    np.save(folder / "y.npy", np.ones(200_000))
    try:
        ax.set_xlim(10.0, 10.1)
    except ss.SourceChangedError:
        pass
    print(plot.badge.get_text())            # y.npy changed on disk: plot it again
    plot = lightspeed.plot_series(plt.subplots()[1], ss.from_npy(folder / "y.npy", step="1 ms"), cache_dir=cache)
    print(plot.message)                     # None: plotted again, from the file as it is now

    # A file that is gone raises at once, pyramid or not.
    (folder / "y.npy").unlink()
    try:
        lightspeed.plot_series(plt.subplots()[1], unchecked, cache_dir=cache)
    except ss.SourceMissingError as error:
        print("raised:", error)             # .../y.npy is not there

    plt.close("all")
