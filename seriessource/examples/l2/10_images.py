"""A recording's images (doc/seriessource.md, section 18.2).

A recording has `images` beside `tables`. An image is one 2-D array in one
file (no parts, joins, templates or following), with a type, a unit, and
for its row axis and its column axis an optional name, unit and
coordinates: a range of centres, stored centres, or stored edges. A
`datetime` axis lines up with a table's `datetime` x on one time axis.

Run: uv run --with h5py --with Pillow python examples/l2/10_images.py
"""

import tempfile
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

import seriessource as ss

rng = np.random.default_rng(0)

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)

    # 1. An image from an .npy: a height map, its rows from north to
    #    south (a range stepping down), its columns east.
    np.save(folder / "height.npy", rng.random((300, 400)))
    height = ss.Image("height", ss.Array2D.npy(folder / "height.npy"), unit="m", label="Height",
                      row_axis=ss.ImageAxis("north", unit="m", centres=ss.Range("29.95", "-0.1")),
                      column_axis=ss.ImageAxis("east", unit="m", centres=ss.Range("0.05", "0.1")))
    survey = ss.RecordingSpec(id="survey", images=[height]).checked()    # no tables: fine
    with survey.open() as recording:
        image = recording.images["height"]
        print(image.shape, image.row_axis.centres()[:2], image.row_axis.edges()[:2])
        # -> (300, 400) [29.95 29.85] [30.  29.9]

    # 2. An image file: a microscope's 8-bit PNG, read with Pillow. Its
    #    rows go down from the top of the picture, so the row axis steps
    #    down to put row 0 at the top of a plot; 0.5 um a pixel.
    pixels = (rng.random((200, 300)) * 255).astype(np.uint8)
    Image.fromarray(pixels).save(folder / "cells.png")
    cells = ss.Image("cells", ss.Array2D.image(folder / "cells.png"), dtype="natural", label="Brightness",
                     row_axis=ss.ImageAxis("y", unit="um", centres=ss.Range("99.75", "-0.5")),
                     column_axis=ss.ImageAxis("x", unit="um", centres=ss.Range("0.25", "0.5")))
    microscope = ss.RecordingSpec(id="microscope", images=[cells]).checked()
    with microscope.open() as recording:
        image = recording.images["cells"]
        print(image.dtype, image.read(rows=slice(0, 1), columns=slice(0, 3)), image.row_axis.edges()[:2])
        # -> int64 [[...]] [100.   99.5]
    print(ss.axis_kind(cells.column_axis), ss.axis_kind(survey.images["height"].row_axis))   # -> number number

    # 3. A spectrogram from HDF5, beside the sound it was made from: a
    #    minute at 50 kHz, windows of 2,048 samples every 1,024
    #    (20.48 ms), each at its window's centre. Rows are frequency,
    #    between stored edges; columns are time, a datetime range.
    fs = 50_000
    sound = rng.normal(size=fs * 60).astype(np.float32)
    starts = np.arange(0, len(sound) - 2048 + 1, 1024)
    windows = np.stack([sound[s:s + 2048] * np.hanning(2048) for s in starts])
    power = 10 * np.log10(np.abs(np.fft.rfft(windows, axis=1)) ** 2 + 1e-12).T   # (1025, 2928)
    edges = np.concatenate([[0.0], (np.arange(1025) + 0.5) * fs / 2048])
    edges[-1] = fs / 2                                                             # 1,026 edges
    with h5py.File(folder / "sound.h5", "w") as f:
        f["sound"] = sound
        f["power"] = power
        f["frequency_edges"] = edges
    spec = ss.RecordingSpec(
        id="sound",
        tables=[ss.Table("sound", x="time",
                         columns=[ss.Column("time", "datetime"), ss.Column("pressure", "double", unit="Pa")],
                         parts=[ss.Part(arrays={"time": ss.Range("2026-12-18T09:00:00Z", "20 us"),
                                                "pressure": ss.Hdf5(folder / "sound.h5", "/sound")})])],
        images=[ss.Image("spectrogram", ss.Array2D.hdf5(folder / "sound.h5", "/power"),
                         unit="dB", label="Power",
                         row_axis=ss.ImageAxis("frequency", unit="Hz",
                                               edges=ss.Hdf5(folder / "sound.h5", "/frequency_edges")),
                         column_axis=ss.ImageAxis("time", centres=ss.Range("2026-12-18T09:00:00.02048Z",
                                                                           "20.48 ms")))]).checked()
    print(spec.images["spectrogram"].column_axis.dtype)                 # -> datetime: from the range's start
    print(ss.axis_kind(spec.tables[0]), ss.axis_kind(spec.images["spectrogram"].column_axis))   # -> utc utc
    with spec.open() as recording:
        image = recording.images["spectrogram"]
        print(image.shape)                                               # -> (1025, 2928)
        print(image.column_axis.centres()[:2])
        # -> ['2026-12-18T09:00:00.020480000' '2026-12-18T09:00:00.040960000']
        print(image.row_axis.centres()[:3])                              # -> [ 6.10351562 24.4140625  48.828125 ]
        first_second = image.read(columns=slice(0, 49))                  # every frequency, 49 windows
        print(first_second.shape, first_second.dtype)                    # -> (1025, 49) float64

    # 4. Writing images, and reading them back from the file alone.
    with ss.RecordingWriter(folder / "map.h5") as out:
        out.image("height", rng.random((300, 400)), unit="m", label="Height",
                  row_axis=ss.ImageAxis("north", unit="m", centres=ss.Range("29.95", "-0.1")),
                  column_axis=ss.ImageAxis("east", unit="m", edges=np.linspace(0, 40, 401)))
        out.image("land", rng.integers(0, 3, size=(300, 400)), dtype="category",
                  categories={0: "water", 1: "field", 2: "wood"})
    loaded = ss.load(folder / "map.h5")                                  # the spec stored inside
    print([image.name for image in loaded.images])                      # -> ['height', 'land']
    with loaded.open() as recording:
        print(recording.images["land"].read().dtype)                     # -> int64: codes
        print(recording.images["height"].column_axis.edges()[:3])        # -> [0.  0.1 0.2]

    # 5. Refused rather than guessed.
    try:
        ss.ImageAxis("x", edges=ss.Range("0", "0.1"))
    except ss.SpecError as error:
        print("refused:", error)     # a range is centres: give centres=, half a step in from the first edge
    try:
        ss.ImageAxis("time", centres=ss.Range("2026-12-18T09:00:00Z", "-1 s"))
    except ss.SpecError as error:
        print("refused:", error)     # a datetime axis steps up
    bad = ss.Image("spectrogram", ss.Array2D.hdf5(folder / "sound.h5", "/power"),
                   row_axis=ss.ImageAxis(edges=ss.Hdf5(folder / "sound.h5", "/sound")))
    try:
        with ss.RecordingSpec(id="bad", images=[bad]).open() as recording:
            recording.images["spectrogram"].row_axis.edges()
    except ss.SourceChangedError as error:
        print("refused:", error)     # image 'spectrogram', rowAxis edges has 3,000,000 values: 1,025 rows need 1,026 edges
    try:
        with ss.RecordingWriter(folder / "counts.h5") as out:
            out.image("counts", rng.integers(0, 10, size=(4, 4)))        # integers, no dtype=
    except ValueError as error:
        print("refused:", error)     # image 'counts' holds int64: give dtype= ("integer", "natural", "boolean" or ...
    try:
        with ss.RecordingWriter(folder / "map.csv") as out:
            out.image("height", np.zeros((4, 4)))
    except ValueError as error:
        print("refused:", error)     # an image is written to one HDF5 file

