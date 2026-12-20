"""Writing a figure package with its data, and opening it.

A package holds the recordings it draws (`held`) and may draw recordings
it does not hold (`referenced`), which whoever adds the figure must have.
`figo.write` takes a recording for every dataset the package lists, checks
the figure against all of them, and holds the held ones: a zip (`.figo`)
holds a verified copy of each file (`ss.bundle`); a folder (`.figof`)
names the files where they are. `figo.open` checks everything again.

Run: uv run python examples/02_write_and_open.py
"""

import tempfile
from pathlib import Path

import numpy as np
import seriessource as ss

import figo

# A preview is a PNG the caller drew (figo never draws): here, one white pixel.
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

    package = figo.FigurePackage(
        datasets=[figo.HeldDataset.of(simulation), figo.ReferencedDataset.of(rig)],
        figure=figo.Figure(id="two-panels", title="A simulation and the rig", panels=[
            figo.Panel(id="phase", x=figo.ContinuousAxis(label="Prey", share_group="phase-x"),
                       y=figo.ContinuousAxis(label="Predators"),
                       artists=[figo.Line(data="simulation", x="prey", y="predator"),
                                figo.Scatter(data="simulation", x="prey", y="predator", color_by="season")]),
            figo.Panel(id="force", x=figo.TimeAxis(label="Time (UTC)"), y=figo.ContinuousAxis(label="Force", unit="N"),
                       artists=[figo.TimeSeries(data="rig", y="force", color="steelblue")]),
        ]),
        views=[figo.View(id="two-panels")])

    recordings = [simulation, rig]
    zipped = figo.write(folder / "two-panels.figo", package, recordings, preview_png=PREVIEW)
    print(sorted(__import__("zipfile").ZipFile(zipped).namelist()))
    # -> ['datasets/simulation.ssrec', 'datasets/simulation/predator.npy', 'datasets/simulation/prey.npy',
    #     'datasets/simulation/season.npy', 'preview.png', 'spec.json']
    again = folder / "again.figo"
    figo.write(again, package, recordings, preview_png=PREVIEW)
    assert again.read_bytes() == zipped.read_bytes()      # the same figure is the same bytes
    figo.write(folder / "two-panels.figof", package, recordings, preview_png=PREVIEW)   # names the .npy where they are

    for path in (zipped, folder / "two-panels.figof"):
        with figo.open(path) as opened:                   # entries, document, held data, all checked
            assert opened.package == package
            print(path.name, sorted(opened.held), opened.held["simulation"].data_sha256() == simulation.data_sha256())
            # -> two-panels.figo ['simulation'] True
            # The rig is referenced: checked by whoever has it, here a report adding the figure.
            figo.check(opened.package, [*opened.held.values(), rig])

    # Written again over itself only when asked.
    try:
        figo.write(zipped, package, recordings, preview_png=PREVIEW)
    except FileExistsError as error:
        print("refused:", error)
    figo.write(zipped, package, recordings, preview_png=PREVIEW, overwrite=True)

    # A figure is one thing: panels, a table or a map. A map's GeoJSON
    # layers are files the package holds, given as bytes, as the preview is.
    np.save(folder / "lon.npy", np.array([-0.13, -2.24, -1.55]))
    np.save(folder / "lat.npy", np.array([51.51, 53.48, 53.80]))
    places = ss.RecordingSpec(id="places", tables=[ss.Table(
        "places", columns=[ss.Column("longitude", "double"), ss.Column("latitude", "double")],
        parts=[ss.Part(arrays={"longitude": ss.Npy(folder / "lon.npy"),
                               "latitude": ss.Npy(folder / "lat.npy")})])]).checked()
    outline = b'{"type": "Feature", "properties": null, "geometry": {"type": "Polygon", ' \
              b'"coordinates": [[[-6, 50], [2, 50], [2, 58], [-6, 58], [-6, 50]]]}}'
    a_map = figo.FigurePackage(
        datasets=[figo.HeldDataset.of(places)],
        figure=figo.Figure(id="places", title="Places", map=figo.Map(
            layers=[figo.GeoJsonLayer(file="maps/outline.geojson", label="Outline")],   # fill #eeeeee, stroke #888888
            points=[figo.MapPoints(data="places", longitude="longitude", latitude="latitude")])),
        views=[figo.View(id="places")])
    mapped = figo.write(folder / "places.figo", a_map, [places], preview_png=PREVIEW,
                        map_files={"maps/outline.geojson": outline})
    with figo.open(mapped) as opened:
        print(sorted(opened.map_files))                  # -> ['maps/outline.geojson']
    try:
        figo.write(folder / "both.figo", figo.FigurePackage(
            datasets=[figo.HeldDataset.of(places)],
            figure=figo.Figure(id="places", title="Places", map=a_map.figure.map,
                               table=figo.Table(data="places")),
            views=[figo.View(id="places")]), [places], preview_png=PREVIEW,
            map_files={"maps/outline.geojson": outline})
    except figo.FormatError as error:
        print("refused:", error)   # -> figure: a figure is one thing: ..., not table and map
