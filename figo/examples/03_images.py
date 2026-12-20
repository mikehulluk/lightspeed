"""Images: an `image` artist draws one of a recording's `images`
(doc/seriessource.md, sections 5.6 and 7.8), each cell coloured by its value.

The image's columns go across the panel's x axis and its rows up its y
axis; each axis of the panel is the kind its image axis is (`ss.axis_kind`:
moments on a time axis, numbers on a continuous one). An image file stores
row 0 at the top, so it is shown upright with `inverted` on the y axis.

Run: uv run --with h5py python examples/03_images.py
"""

import tempfile
from pathlib import Path

import h5py
import numpy as np
import seriessource as ss

import figo

PREVIEW = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108000000003a7e9b55"
                        "0000000a49444154789c63f80f0001010100b138f6140000000049454e44ae426082")
rng = np.random.default_rng(0)

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)

    # 1. A camera frame, 0.1 mm a pixel, its rows from the top (positions in
    #    mm along x and y), drawn upright and to scale.
    np.save(folder / "frame.npy", rng.integers(0, 4096, size=(480, 640)).astype(np.uint16))
    camera = ss.RecordingSpec(id="camera", images=[ss.Image(
        "frame", ss.Array2D.npy(folder / "frame.npy"), dtype="natural", label="Counts",
        row_axis=ss.ImageAxis("y", unit="mm", centres=ss.Range("0.05", "0.1")),
        column_axis=ss.ImageAxis("x", unit="mm", centres=ss.Range("0.05", "0.1")))]).checked()
    frame = figo.Panel(
        id="frame", legend=False,
        # Its own share group: x axes without one are linked, and the others are times.
        x=figo.ContinuousAxis(label="x", unit="mm", share_group="frame-x"),
        y=figo.ContinuousAxis(label="y", unit="mm", inverted=True),   # row 0 at the top
        artists=[figo.Image(data="camera", image="frame", colormap="gray", vmin=0, vmax=4095,
                            aspect="equal", color_label="Counts", missing_color="#ff00ff")])

    # 2. A spectrogram under its sound, on one time axis: time across (a
    #    datetime range of window centres), frequency up between stored edges.
    with h5py.File(folder / "sound.h5", "w") as f:
        f["sound"] = rng.normal(size=50_000).astype(np.float32)
        f["power"] = rng.normal(-60, 10, size=(129, 48))
        f["edges"] = np.linspace(0, 25_000, 130)
    sound = ss.RecordingSpec(
        id="sound",
        tables=[ss.Table("sound", x="time", columns=[ss.Column("time", "datetime"), ss.Column("pressure", "double")],
                         parts=[ss.Part(arrays={"time": ss.Range("2026-12-18T09:00:00Z", "20 us"),
                                                "pressure": ss.Hdf5(folder / "sound.h5", "/sound")})])],
        images=[ss.Image("spectrogram", ss.Array2D.hdf5(folder / "sound.h5", "/power"), unit="dB", label="Power",
                         row_axis=ss.ImageAxis("frequency", unit="Hz", edges=ss.Hdf5(folder / "sound.h5", "/edges")),
                         column_axis=ss.ImageAxis("time", centres=ss.Range("2026-12-18T09:00:00.0102Z",
                                                                           "20.48 ms")))]).checked()
    print(ss.axis_kind(sound.images["spectrogram"].column_axis))      # -> utc: on a time axis
    signal = figo.Panel(id="signal", x=figo.TimeAxis(), y=figo.ContinuousAxis(label="Pressure"),
                        artists=[figo.TimeSeries(data="sound", y="pressure")])
    spectrogram = figo.Panel(id="spectrogram", x=figo.TimeAxis(label="Time (UTC)"),
                             y=figo.ContinuousAxis(label="Frequency", unit="Hz"),
                             artists=[figo.Image(data="sound", image="spectrogram", colormap="magma",
                                                 vmin=-120, vmax=-20, color_label="Power (dB)")])

    package = figo.FigurePackage(
        datasets=[figo.HeldDataset.of(camera), figo.HeldDataset.of(sound)],
        figure=figo.Figure(id="images", title="A frame, and a sound", panels=[frame, signal, spectrogram]),
        views=[figo.View(id="images")])
    path = figo.write(folder / "images.figo", package, [camera, sound], preview_png=PREVIEW)
    with figo.open(path) as opened:
        print([a.image for p in opened.package.figure.panels for a in p.artists if isinstance(a, figo.Image)])
        # -> ['frame', 'spectrogram']

    # 3. What an image may not be.
    def refused(artist, x=figo.ContinuousAxis(label="x"), y=figo.ContinuousAxis(label="y")):
        bad = figo.FigurePackage(datasets=package.datasets, views=package.views, figure=figo.Figure(
            id="images", title="bad", panels=[figo.Panel(id="p", x=x, y=y, artists=[artist])]))
        try:
            figo.check(bad, [camera, sound])
        except figo.Error as error:
            print("refused:", error)

    refused(figo.Image(data="camera", image="frame", colormap="jet"))
    # -> figure.panels[0].artists[0].colormap: 'jet' is not one of 'viridis', 'viridis_r', ...
    refused(figo.Image(data="sound", image="spectrogram"))
    # -> image 'spectrogram''s column axis is utc, which goes on a time axis, and the panel's x axis is continuous
    refused(figo.Image(data="camera", image="frame", scale="log", vmin=0))
    # -> figure.panels[0].artists[0].vmin: 0: a log scale needs vmin greater than 0
    refused(figo.Image(data="sound", image="pressure"), x=figo.TimeAxis())
    # -> 'pressure' is a column of dataset 'sound', not an image
