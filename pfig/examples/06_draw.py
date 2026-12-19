"""Drawing a figure package with matplotlib.

Needs matplotlib and lightspeed: pip install "pfig[mpl]".

`pfig.mpl.draw` draws a package's figure - any package, captured or
written with pfig's model - on a matplotlib figure: one of its views, its
parameters at their defaults or as given, its text in matplotlib's type or
a `FigureText` of your own. `pfig.mpl.preview_png` draws the preview a
package holds. Here the package is written with pfig's model and
seriessource's writer, then drawn.

Run: uv run python examples/06_draw.py
"""

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import seriessource as ss

import pfig
import pfig.mpl

OUT = Path(__file__).parent / "_build"
OUT.mkdir(exist_ok=True)

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)

    # A predator-prey simulation, written with seriessource's writer.
    day = np.arange(0.0, 200.0, 0.5)
    prey = 40 + 10 * np.sin(day / 10)
    predator = 9 + 3 * np.sin(day / 10 - 1.2)
    with ss.RecordingWriter(folder / "simulation.csv", id="simulation") as out:
        out.table("populations", columns=[ss.Column("day", "double", unit="day"), ss.Column("prey", "double"),
                                          ss.Column("predator", "double")], x="day")
        out.write("populations", {"day": day, "prey": prey, "predator": predator})
    simulation = out.spec

    pick = pfig.DiscreteParameter(id="species", label="Species", default="both", options=[
        pfig.Option(value="both", label="Both"), pfig.Option(value="prey", label="Prey only")])
    package = pfig.FigurePackage(
        datasets=[pfig.HeldDataset.of(simulation)],
        parameters=[pick],
        figure=pfig.Figure(id="populations", title="Populations", forms=[
            pfig.Form(controls=[pfig.Dropdown(parameter="species")])], panels=[
            pfig.Panel(id="over-time",
                       x=pfig.ContinuousAxis(label="Day", share_group="day"), y=pfig.ContinuousAxis(label="Population"),
                       artists=[pfig.Line(data="simulation", y="prey", label="Prey"),
                                pfig.Line(data="simulation", y="predator", label="Predators",
                                          visible_when=pfig.VisibleWhen(parameter="species", equals="both"))]),
            pfig.Panel(id="phase",
                       x=pfig.ContinuousAxis(label="Prey", share_group="prey"), y=pfig.ContinuousAxis(label="Predators"),
                       artists=[pfig.Line(data="simulation", x="prey", y="predator", label="Trajectory", color="#7a3e9d")]),
        ]),
        views=[pfig.View(id="populations"),
               pfig.View(id="populations-season", actions=[
                   pfig.SetLimits(panel="over-time", axis="x", range=pfig.NumberRange(lower=50, upper=110)),
                   pfig.AddDecoration(panel="over-time", decoration=pfig.XSpan(
                       range=pfig.NumberRange(lower=60, upper=80), label="a season"))])])

    # The whole figure, and one of its views, each on a figure of its own.
    figure = pfig.mpl.draw(package, [simulation])
    figure.savefig(OUT / "populations.png")
    print([axes.get_xlabel() for axes in figure.axes])            # ['Day', 'Prey']
    zoomed = pfig.mpl.draw(package, [simulation], view="populations-season", parameters={"species": "prey"})
    print([float(limit) for limit in zoomed.axes[0].get_xlim()], len(zoomed.axes[0].get_lines()))   # [50.0, 110.0] 1
    zoomed.savefig(OUT / "populations-season.png")

    # Written, opened and drawn back: an opened package brings its recordings.
    pfig.write(folder / "populations.pfig", package, [simulation],
               preview_png=pfig.mpl.preview_png(package, [simulation]))
    with pfig.open(folder / "populations.pfig") as opened:
        pfig.mpl.draw(opened).savefig(OUT / "populations-opened.png")
        print(opened.preview_png[:4] == b"\x89PNG")             # True

    # On axes of your own: give the figure to draw on.
    import matplotlib.pyplot as plt

    mine = plt.figure(figsize=(8, 5), layout="constrained")
    pfig.mpl.draw(package, [simulation], mine)
    print(len(mine.axes))                                         # 2
    plt.close(mine)

print((OUT / "populations.png").exists())                          # True
