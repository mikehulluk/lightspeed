"""How long a plot lives, and handing plot_series to an Axes-like object.

See doc/seriessource.md, section 13.2.

The Axes keeps a plot alive, so a result that is not kept still follows the
zoom. A plot is closed by close(), by a with block, or by its figure
closing, never by garbage collection; once closed its artists stay as last
drawn, and its files and pyramids are closed.

An object that defines __lightspeed_plot_series__ draws the series itself:
plot_series calls it as hook(spec, column=column, **options).

Run: uv run python examples/seriessource/08_lifetime_and_hook.py
"""

import gc
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backend_bases import CloseEvent

import lightspeed
import lightspeed.mpl
import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    cache = folder / "cache"
    np.save(folder / "y.npy", np.sin(np.arange(100_000) / 100))
    spec = ss.from_npy(folder / "y.npy", step="1 ms")

    # Not kept, and still following the zoom.
    fig, ax = plt.subplots()
    lightspeed.mpl.plot_series(ax, spec, cache_folder=cache)
    gc.collect()
    ax.set_xlim(1.0, 1.1)
    print(len(ax.lines[0].get_xdata()))     # 101: the raw samples in view

    # Closed: the artists stay as they were.
    plot = lightspeed.mpl.plot_series(plt.subplots()[1], spec, cache_folder=cache)
    plot.close()
    plot.lines[0].axes.set_xlim(1.0, 1.1)
    print(len(plot.lines[0].get_xdata()) > 101)   # True: still the whole series' envelope

    with lightspeed.mpl.plot_series(plt.subplots()[1], spec, cache_folder=cache) as plot:
        print(plot.view.full_x_range())     # (0.0, 99.999)

    # A figure closing closes its plots (a window's close button, or this).
    fig, ax = plt.subplots()
    plot = lightspeed.mpl.plot_series(ax, spec, cache_folder=cache)
    CloseEvent("close_event", fig.canvas)._process()
    print(plot.closed)                      # True

    # The hook: an Axes-like object that keeps what it is asked to draw.
    class Recorder:
        def __lightspeed_plot_series__(self, spec, column=None, **options):
            return ("recorded", spec.id, column, options["label"])

    print(lightspeed.mpl.plot_series(Recorder(), spec, "y", label="force"))   # ('recorded', 'y', 'y', 'force')

    plt.close("all")
