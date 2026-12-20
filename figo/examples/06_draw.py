"""Drawing a figure package with matplotlib.

Needs matplotlib and lightspeed: pip install "figo-format[mpl]".

`figo.mpl.draw` draws a package's figure - any package, captured or
written with figo's model - on a matplotlib figure: one of its views, its
parameters at their defaults or as given, its text in matplotlib's type or
a `FigureText` of your own. `figo.mpl.preview_png` draws the preview a
package holds. Here the package is written with figo's model and
seriessource's writer, then drawn.

Run: uv run python examples/06_draw.py
"""

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import seriessource as ss

import figo
import figo.mpl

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

    pick = figo.DiscreteParameter(id="species", label="Species", default="both", options=[
        figo.Option(value="both", label="Both"), figo.Option(value="prey", label="Prey only")])
    package = figo.FigurePackage(
        datasets=[figo.HeldDataset.of(simulation)],
        parameters=[pick],
        figure=figo.Figure(id="populations", title="Populations", forms=[
            figo.Form(controls=[figo.Dropdown(parameter="species")])], panels=[
            figo.Panel(id="over-time",
                       x=figo.ContinuousAxis(label="Day", share_group="day"), y=figo.ContinuousAxis(label="Population"),
                       artists=[figo.Line(data="simulation", y="prey", label="Prey"),
                                figo.Line(data="simulation", y="predator", label="Predators",
                                          visible_when=figo.VisibleWhen(parameter="species", equals="both"))]),
            figo.Panel(id="phase",
                       x=figo.ContinuousAxis(label="Prey", share_group="prey"), y=figo.ContinuousAxis(label="Predators"),
                       artists=[figo.Line(data="simulation", x="prey", y="predator", label="Trajectory", color="#7a3e9d")]),
        ]),
        views=[figo.View(id="populations"),
               figo.View(id="populations-season", actions=[
                   figo.SetLimits(panel="over-time", axis="x", range=figo.NumberRange(lower=50, upper=110)),
                   figo.AddDecoration(panel="over-time", decoration=figo.XSpan(
                       range=figo.NumberRange(lower=60, upper=80), label="a season"))])])

    # The whole figure, and one of its views, each on a figure of its own.
    figure = figo.mpl.draw(package, [simulation])
    figure.savefig(OUT / "populations.png")
    print([axes.get_xlabel() for axes in figure.axes])            # ['Day', 'Prey']
    zoomed = figo.mpl.draw(package, [simulation], view="populations-season", parameters={"species": "prey"})
    print([float(limit) for limit in zoomed.axes[0].get_xlim()], len(zoomed.axes[0].get_lines()))   # [50.0, 110.0] 1
    zoomed.savefig(OUT / "populations-season.png")

    # Written, opened and drawn back: an opened package brings its recordings.
    figo.write(folder / "populations.figo", package, [simulation],
               preview_png=figo.mpl.preview_png(package, [simulation]))
    with figo.open(folder / "populations.figo") as opened:
        figo.mpl.draw(opened).savefig(OUT / "populations-opened.png")
        print(opened.preview_png[:4] == b"\x89PNG")             # True

    # On axes of your own: give the figure to draw on.
    import matplotlib.pyplot as plt

    mine = plt.figure(figsize=(8, 5), layout="constrained")
    figo.mpl.draw(package, [simulation], mine)
    print(len(mine.axes))                                         # 2
    plt.close(mine)

print((OUT / "populations.png").exists())                          # True
