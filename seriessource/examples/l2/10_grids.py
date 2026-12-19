"""PROPOSAL (doc/seriessource.md, section 18): columns that hold an array per row.

Not built yet. This is the interface to build to, shown to the owner first;
the code is in `proposal()`, which is never called, so the examples test
still passes. When step N2 is built, the wrapper goes and the script runs.

A column may name cell axes: each row of it is an array. The table's rows
are still rows, with the table's x, parts, gaps and status, so a
spectrogram lines up with any other table on one time axis.

  want                        is
  a spectrogram               x "time"; a column with axis "frequency"
  a stack of frames           x "time"; a column with axes "y", "x"
  a single image              no x, one row; a column with axes "y", "x"

Run (once built): uv run --with h5py python examples/l2/10_grids.py
"""


def proposal() -> None:
    import tempfile
    from pathlib import Path

    import h5py
    import numpy as np

    import seriessource as ss

    fs = 50_000                                     # sound at 50 kHz: one sample every 20 us
    rng = np.random.default_rng(0)
    sound = rng.normal(size=fs * 60).astype(np.float32)   # a minute

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)

        # 1. A spectrogram, written as it is computed: windows of 2,048
        #    samples every 1,024 (20.48 ms), 1,025 frequencies 24.4140625 Hz
        #    apart. Each row is at its window's centre: 1,024 samples in.
        start = "2026-12-18T09:00:00Z"
        with ss.RecordingWriter(folder / "sound.h5") as out:
            out.table("sound", x=ss.Range(start, "20 us"), columns=[ss.Column("pressure", "double", unit="Pa")])
            out.write("sound", {"pressure": sound})
            out.table("spectrogram", x=ss.Range("2026-12-18T09:00:00.02048Z", "20.48 ms"),
                      columns=[ss.Column("power", "double", unit="dB", label="Power",
                                         axes=[ss.Axis("frequency", 1025, coords=ss.Range(0, "24.4140625"),
                                                       unit="Hz", label="Frequency")])])
            window = np.hanning(2048)
            for first in range(0, len(sound) - 2048 + 1, 1024 * 64):            # 64 rows a write
                starts = np.arange(first, min(first + 1024 * 64, len(sound) - 2048 + 1), 1024)
                windows = np.stack([sound[s:s + 2048] * window for s in starts])
                power = 10 * np.log10(np.abs(np.fft.rfft(windows, axis=1)) ** 2 + 1e-12)
                out.write("spectrogram", {"power": power})                     # shape (n, 1025)
        spec = out.spec

        print(spec.tables[1].columns["power"].axes)
        # -> (Axis('frequency', 1025, coords=Range(start='0', step='24.4140625'), unit='Hz', label='Frequency'),)

        # Both tables have a datetime x: one time axis, so they line up.
        import lightspeed
        print([lightspeed.axis_kind(table) for table in spec.tables])           # -> ['utc', 'utc']

        with spec.open() as recording:
            part = next(recording.table_of("power").parts())
            power = part.arrays["power"]                                       # an N-D reader of doubles
            print(power.shape)                                                 # -> (2928, 1025)
            print(part.x.read_range(0, 2))
            # -> ['2026-12-18T09:00:00.020480000' '2026-12-18T09:00:00.040960000']
            print(power.read_region(np.s_[100:110, 40:42]).shape)              # -> (10, 2)
            print(recording.axis_values("power", "frequency")[:3])             # -> [ 0.  24.4140625  48.828125]
            print(recording.axis_edges("power", "frequency")[:2])              # -> [-12.20703125  12.20703125]

        # 2. A stack of frames over time, from a camera's own file, with a
        #    CSV of frame times beside it: a table whose x is stored.
        with h5py.File(folder / "camera.h5", "w") as f:
            f["frames"] = rng.integers(0, 4096, size=(30, 480, 640), dtype=np.uint16)
        (folder / "times.csv").write_text("t (s)\n" + "".join(f"{i / 30 + 0.001 * (i % 3):.4f}\n" for i in range(30)))
        camera = ss.Table(
            "camera", x="time",
            columns=[ss.Column("time", "datetime"),
                     ss.Column("frame", "natural", label="Counts",
                               axes=[ss.Axis("y", 480, coords=ss.Range("0.005", "0.01"), unit="mm"),
                                     ss.Axis("x", 640, coords=ss.Range("0.005", "0.01"), unit="mm")])],
            parts=[ss.Part(arrays={"time": ss.Csv(folder / "times.csv", "t (s)", unit="s", origin=start),
                                   "frame": ss.Hdf5(folder / "camera.h5", "/frames")})])

        # 3. A single image: an ordinary 2-D .npy is one row, since its rank
        #    equals the column's axes. Rows of an image may step down.
        np.save(folder / "map.npy", rng.random((300, 400)))
        image = ss.from_npy(folder / "map.npy", axes=[ss.Axis("y", 300, coords=ss.Range("29.95", "-0.1"), unit="m"),
                                                      ss.Axis("x", 400, coords=ss.Range("0.05", "0.1"), unit="m")])
        print(image.tables[0].x, image.tables[0].parts[0].row_count)          # -> None 1

        lab = ss.RecordingSpec(id="lab", tables=[*spec.tables, camera, *image.renamed({"map": "height"}).tables])
        lab = lab.checked()
        print(lab.identity()[:12])

        # 4. Rules that explode rather than guess.
        try:
            ss.from_hdf5(folder / "camera.h5", "/frames", step="33 ms")      # 3-D, no axes= given
        except ss.SpecError as error:
            print("refused:", error)     # /frames is 3-D: give axes= for its last 2 axes (or 3 for one row)
        try:
            ss.Column("frame", "text", axes=[ss.Axis("y", 480)])
        except ss.SpecError as error:
            print("refused:", error)     # a column with axes is double, integer, natural, boolean or category
        try:
            lightspeed.RecordingView(lab, "power")
        except ValueError as error:
            print("refused:", error)     # power holds 1,025 values per row: draw it with an image
        try:
            with ss.RecordingWriter(folder / "spec.csv") as out:
                out.table("s", columns=[ss.Column("power", "double", axes=[ss.Axis("frequency", 4)])])
        except ValueError as error:
            print("refused:", error)     # a CSV holds one value per cell: write power to HDF5


print("PROPOSAL (doc section 18): columns with cell axes at level 2; not built yet, so nothing runs")
