"""Capturing a figure from matplotlib, and writing it as a figure package.

Needs matplotlib and lightspeed: pip install "figo-format[mpl]".

`figo.mpl.subplots` is `plt.subplots`, but each call on its axes also
records figo's model: `plot` a `Line`, `scatter` a `Scatter`, `axvspan` an
`XSpan`, the labels, limits and scales the panel's axes. The arrays become
a recording the package holds, written with seriessource's writer. What a
package cannot hold still draws, with a `CaptureWarning`.
`with figo.mpl.capture():` does the same for an unmodified pyplot script.

Run: uv run python examples/05_capture.py
"""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import figo
import figo.mpl

OUT = Path(__file__).parent / "_build"
OUT.mkdir(exist_ok=True)

# An ordinary matplotlib script, two panels sharing their x axis.
t = np.linspace(0.0, 4 * np.pi, 400)
fig, (top, bottom) = figo.mpl.subplots(2, 1, sharex=True, figsize=(6, 4), height_ratios=[2, 1])
top.plot(t, np.sin(t), label="sin", name="sin", x_name="t")
top.plot(t, np.cos(t), "--", label="cos", name="cos")
top.axhline(0.0, color="#888888", linewidth=0.8)
top.set_ylabel("Amplitude")
top.legend()
bottom.scatter(t[::8], (np.sin(t) * np.cos(t))[::8], s=12, color="#2c7fb8", label="sin × cos")
bottom.set_xlabel("Time (s)")
bottom.set_ylim(-0.6, 0.6)
fig.savefig(OUT / "waves-matplotlib.png")                 # still an ordinary matplotlib figure

# What the figure is, and a view of it: the first cycle, its falling half shaded.
fig.configure(id="waves", title="Two waves", caption="A sine and a cosine, and their product.")
fig.view("waves-first-cycle").xlim(0.0, 2 * np.pi).vspan(np.pi / 2, 3 * np.pi / 2, label="falling", alpha=0.2)

path = fig.write_figo(OUT / "waves.figo")
print(path.name)                                          # waves.figo
with figo.open(path) as opened:
    figure = opened.package.figure
    print([panel.id for panel in figure.panels])          # ['waves-plot', 'waves-plot2']
    print([type(artist).__name__ for artist in figure.panels[0].artists])   # ['Line', 'Line']
    print([view.id for view in opened.package.views])     # ['waves-first-cycle']
    print(sorted(opened.held))                            # ['waves-data']: the arrays, held

# An unmodified pyplot script, captured. A call the package cannot hold (a
# hatch) still draws, and says so.
with warnings.catch_warnings(record=True) as caught, figo.mpl.capture() as figures:
    warnings.simplefilter("always", figo.mpl.CaptureWarning)
    plt.figure()
    plt.plot([1, 2, 3, 4], [1, 4, 9, 16], "o-", label="squares")
    plt.fill_between([1, 2, 3, 4], [1, 4, 9, 16], hatch="//")
    plt.xlabel("n")
print(len(figures), [str(warning.message).split(" - ")[0] for warning in caught][:1])
figures[0].configure(id="squares", title="Squares").write_figo(OUT / "squares.figof")   # a folder
print((OUT / "squares.figof" / "spec.json").exists())     # True
plt.close("all")
