"""PROPOSAL (doc/seriessource.md, section 18): a recording's images.

Not built yet. This is the interface to build to, shown to the owner first;
the code is in `proposal()`, which is never called, so the examples test
still passes. When step A2 is built, the wrapper goes and the script runs.

A recording has `images` beside `tables`. An image is one 2-D array in one
file (no parts, joins, templates or following), with a type, a unit, and
for its row axis and its column axis an optional name, unit and
coordinates: a range of centres, stored centres, or stored edges. A
`datetime` axis lines up with a table's `datetime` x on one time axis.

Run (once built): uv run --with h5py python examples/l2/10_images.py
"""


def proposal() -> None:
    import tempfile
    from pathlib import Path

    import h5py
    import numpy as np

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

        # 2. A spectrogram from HDF5, beside the sound it was made from: a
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
        with spec.open() as recording:
            image = recording.images["spectrogram"]
            print(image.shape)                                               # -> (1025, 2928)
            print(image.column_axis.centres()[:2])
            # -> ['2026-12-18T09:00:00.020480000' '2026-12-18T09:00:00.040960000']
            print(image.row_axis.centres()[:3])                              # -> [ 6.10351562 24.4140625  48.828125 ]
            first_second = image.read(columns=slice(0, 49))                  # every frequency, 49 windows
            print(first_second.shape, first_second.dtype)                    # -> (1025, 49) float64

        # 3. Writing images, and reading them back from the file alone.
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

        # 4. Refused rather than guessed.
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
            print("refused:", error)     # rowAxis edges has 3,000,000 values: 1,025 rows need 1,026 edges
        try:
            with ss.RecordingWriter(folder / "counts.h5") as out:
                out.image("counts", rng.integers(0, 10, size=(4, 4)))        # integers, no dtype=
        except ValueError as error:
            print("refused:", error)     # counts holds int64: give dtype= ("integer", "natural" or "category")
        try:
            with ss.RecordingWriter(folder / "map.csv") as out:
                out.image("height", np.zeros((4, 4)))
        except ValueError as error:
            print("refused:", error)     # an image is written to one HDF5 file


print("PROPOSAL (doc section 18): a recording's images at level 2; not built yet, so nothing runs")
