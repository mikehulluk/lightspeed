"""Level 4: write arrays from memory to an HDF5 file that holds its own spec.

Built in step 7 (doc/seriessource.md section 12).

`RecordingWriter` writes rows as they come, a block of 65,536 at a time,
hashing each block on the way, and gives back the checked `RecordingSpec`
that reads what it wrote. The spec is also stored inside the file (as the
dataset /seriessource.json, naming its own file as {"kind": "self"}), so
`ss.load("run.h5")` reads it, wherever the file has been moved.

Run: uv run --with h5py python examples/l4/01_write_hdf5.py
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np

import seriessource as ss


def column(spec, name):
    """Every value of a column, through all its parts."""
    with spec.open() as recording:
        parts = [p.arrays[name].read_range(0, p.row_count) for p in recording.table_of(name).parts()]
    return np.concatenate(parts)


with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    x = np.linspace(0, 1, 200_000)
    force = np.sin(x * 50).astype(np.float32)          # float32 stays float32 in the file

    with ss.RecordingWriter(folder / "run.h5", id="rig") as out:
        # x: a range of times, a column "time" with nothing stored.
        out.table("t", x=ss.Range("2026-12-18T09:00:00Z", "1 ms"),
                  columns=[ss.Column("x", "double", unit="mm"), ss.Column("force", "double", unit="N")])
        for start in range(0, 200_000, 50_000):        # call as often as data arrives
            out.write("t", {"x": x[start:start + 50_000], "force": force[start:start + 50_000]})
    spec = out.spec                                    # checked: block checks and row counts
    part = spec.tables[0].parts[0]
    print(part.row_count, len(part.arrays["force"].check.blocks))   # 200000 4

    values = column(spec, "force")
    print(values.dtype, np.array_equal(values, force.astype(np.float64)))   # float64 True: exactly as written

    # The file holds its own spec: move it, and load it from where it is now.
    shutil.move(folder / "run.h5", folder / "moved.h5")
    loaded = ss.load(folder / "moved.h5")
    print(loaded.identity() == spec.identity())        # True: the same values, wherever they are
    print(loaded.tables[0].parts[0].arrays["x"].file)  # .../moved.h5

    # A writer that fails leaves no file: rows are written to a hidden
    # temporary file, renamed into place only when the writer closes.
    try:
        with ss.RecordingWriter(folder / "broken.h5") as out:
            out.table("t", columns=[ss.Column("v", "double")])
            out.write("t", {"v": [1.0, 2.0]})
            raise RuntimeError("the instrument stopped")
    except RuntimeError:
        pass
    print(sorted(p.name for p in folder.iterdir()))    # ['moved.h5']
