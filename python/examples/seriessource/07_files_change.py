"""When a file changes under a plot: a badge says what to do.

See doc/seriessource.md, section 6, and python/README.md (errors while drawing).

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
    np.save(folder / "run.npy", np.zeros(5_000_000, dtype=np.float32))
    np.save(folder / "y.npy", np.zeros(200_000))

    # Checked, then edited in block 1 (rows 65,536 to 131,071).
    checked = ss.from_npy(folder / "run.npy", step="1 ms").checked()
    lightspeed.mpl.plot_series(plt.subplots()[1], checked, cache_folder=cache).close()   # builds its pyramid
    fig, ax = plt.subplots()
    plot = lightspeed.mpl.plot_series(ax, checked, cache_folder=cache)    # drawn from the pyramid: no values read
    edited = np.zeros(5_000_000, dtype=np.float32)
    edited[70_000] = 5.0
    np.save(folder / "run.npy", edited)
    try:
        ax.set_xlim(69.99, 70.01)            # zoomed in: block 1 is read, and does not match
    except ss.SourceChangedError:
        pass
    print(plot.message)
    # run.npy is not the data this spec was checked against (block 1): restore the file, or make the spec again
    print(len(plot.lines[0].get_xdata()))   # 0: blanked, and it draws nothing more

    # Unchecked, then edited.
    unchecked = ss.from_npy(folder / "y.npy", step="1 ms")
    fig, ax = plt.subplots()
    plot = lightspeed.mpl.plot_series(ax, unchecked, cache_folder=cache)
    time.sleep(0.01)
    np.save(folder / "y.npy", np.ones(200_000))
    try:
        ax.set_xlim(10.0, 10.1)
    except ss.SourceChangedError:
        pass
    print(plot.badge.get_text())            # y.npy changed on disk: plot it again
    plot = lightspeed.mpl.plot_series(plt.subplots()[1], ss.from_npy(folder / "y.npy", step="1 ms"), cache_folder=cache)
    print(plot.message)                     # None: plotted again, from the file as it is now

    # A file that is gone raises at once, pyramid or not.
    (folder / "y.npy").unlink()
    try:
        lightspeed.mpl.plot_series(plt.subplots()[1], unchecked, cache_folder=cache)
    except ss.SourceMissingError as error:
        print("raised:", error)             # .../y.npy is not there

    plt.close("all")
