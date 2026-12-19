"""Writing a figure package with its data, and opening it.

A package holds the recordings it draws (`held`) and may draw recordings
it does not hold (`referenced`), which whoever adds the figure must have.
`pfig.write` takes a recording for every dataset the package lists, checks
the figure against all of them, and holds the held ones: a zip (`.pfig`)
holds a verified copy of each file (`ss.bundle`); a folder (`.pfigf`)
names the files where they are. `pfig.open` checks everything again.

Run: uv run python examples/02_write_and_open.py
"""

import tempfile
from pathlib import Path

import numpy as np
import seriessource as ss

import pfig

# A preview is a PNG the caller drew (pfig never draws): here, one white pixel.
PREVIEW = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108000000003a7e9b55"
                        "0000000a49444154789c63f80f0001010100b138f6140000000049454e44ae426082")

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)

    # Two recordings: a simulation the figure holds, and a rig's force a
    # data step shared, which the figure only refers to.
    days = np.arange(200.0)
    np.save(folder / "prey.npy", 40 + 10 * np.sin(days / 10))
    np.save(folder / "predator.npy", 9 + 3 * np.cos(days / 10))
    np.save(folder / "season.npy", (days // 50).astype(np.int64))
    simulation = ss.RecordingSpec(id="simulation", tables=[ss.Table(
        "populations", x="day",
        columns=[ss.Column("day", "double", unit="day"), ss.Column("prey", "double"),
                 ss.Column("predator", "double"), ss.Column("season", "integer")],
        parts=[ss.Part(arrays={"day": ss.Range("0", "1"), "prey": ss.Npy(folder / "prey.npy"),
                               "predator": ss.Npy(folder / "predator.npy"),
                               "season": ss.Npy(folder / "season.npy")})])]).checked()
    np.save(folder / "force.npy", np.random.default_rng(0).normal(size=100_000))
    rig = ss.RecordingSpec(id="rig", tables=[ss.Table(
        "force", x="time", columns=[ss.Column("time", "datetime"), ss.Column("force", "double", unit="N")],
        parts=[ss.Part(arrays={"time": ss.Range("2026-12-18T09:00:00Z", "1 ms"),
                               "force": ss.Npy(folder / "force.npy")})])]).checked()

    package = pfig.FigurePackage(
        datasets=[pfig.HeldDataset.of(simulation), pfig.ReferencedDataset.of(rig)],
        figure=pfig.Figure(id="two-panels", title="A simulation and the rig", panels=[
            pfig.Panel(id="phase", x=pfig.ContinuousAxis(label="Prey", share_group="phase-x"),
                       y=pfig.ContinuousAxis(label="Predators"),
                       artists=[pfig.Line(data="simulation", x="prey", y="predator"),
                                pfig.Scatter(data="simulation", x="prey", y="predator", color_by="season")]),
            pfig.Panel(id="force", x=pfig.TimeAxis(label="Time (UTC)"), y=pfig.ContinuousAxis(label="Force", unit="N"),
                       artists=[pfig.TimeSeries(data="rig", y="force", color="steelblue")]),
        ]),
        views=[pfig.View(id="two-panels")])

    recordings = {"simulation": simulation, "rig": rig}
    zipped = pfig.write(folder / "two-panels.pfig", package, recordings, preview_png=PREVIEW)
    print(sorted(__import__("zipfile").ZipFile(zipped).namelist()))
    # -> ['datasets/simulation.ssrec', 'datasets/simulation/predator.npy', 'datasets/simulation/prey.npy',
    #     'datasets/simulation/season.npy', 'preview.png', 'spec.json']
    again = folder / "again.pfig"
    pfig.write(again, package, recordings, preview_png=PREVIEW)
    assert again.read_bytes() == zipped.read_bytes()      # the same figure is the same bytes
    pfig.write(folder / "two-panels.pfigf", package, recordings, preview_png=PREVIEW)   # names the .npy where they are

    for path in (zipped, folder / "two-panels.pfigf"):
        with pfig.open(path) as opened:                   # entries, document, held data, all checked
            assert opened.package == package
            print(path.name, sorted(opened.held), opened.held["simulation"].identity() == simulation.identity())
            # -> two-panels.pfig ['simulation'] True
            # The rig is referenced: checked by whoever has it, here a report adding the figure.
            pfig.check(opened.package, {**opened.held, "rig": rig})

    # Written again over itself only when asked.
    try:
        pfig.write(zipped, package, recordings, preview_png=PREVIEW)
    except FileExistsError as error:
        print("refused:", error)
    pfig.write(zipped, package, recordings, preview_png=PREVIEW, overwrite=True)
