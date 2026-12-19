"""Level 2, from files: one helper per kind of file gives a RecordingSpec.

See doc/seriessource.md, section 7.

A RecordingSpec says how arrays make a recording: tables of columns, one of
which may be the table's x (what its rows are ordered along, such as when
each row happened), split into parts (one per file, or per stretch of a
file). Helpers describe files as they are and write nothing.

Run: uv run --with h5py python examples/l2/01_from_files.py
"""

import tempfile
from pathlib import Path

import h5py
import numpy as np

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    with h5py.File(folder / "run.h5", "w") as f:
        f["x"] = np.cumsum(np.ones(10_000)) * 0.01
        f["force"] = np.sin(np.arange(10_000) / 100).astype(np.float32)
    np.save(folder / "y.npy", np.arange(5_000, dtype=np.int16))
    np.arange(3_000, dtype="<f4").tofile(folder / "dump.bin")

    # HDF5: datasets are columns, named by their last part (/x is x).
    spec = ss.from_hdf5(folder / "run.h5", ["/x", "/force"], step="1 ms", start="2026-12-18T09:00:00Z")
    print(spec.tables[0].name, [c.name for c in spec.tables[0].columns], spec.tables[0].x)
    # -> t ['time', 'x', 'force'] time
    print(spec.tables[0].parts[0].arrays["time"])
    # -> Range(start='2026-12-18T09:00:00Z', step='1 ms')

    # .npy and raw: one column each, named after the file.
    # Without start=, a step's x is elapsed time: numbers in the step's unit.
    print(ss.from_npy(folder / "y.npy", step="1 ms").tables[0].columns)
    # -> (Column('time', 'double', unit='s'), Column('y', 'integer'))
    print(ss.from_raw(folder / "dump.bin", dtype="<f4", step="20 us").tables[0].columns)
    # -> (Column('time', 'double', unit='s'), Column('dump', 'double'))

    # Reading: opening opens no file; an array opens when it is first used.
    with spec.open() as recording:
        table = recording.table_of("force")
        for part in table.parts():
            print(part.positions)                     # (0, 10000): rows counted through the table
            print(part.x.read_range(0, 2))            # ['2026-12-18T09:00:00.000000000' '2026-12-18T09:00:00.001000000']
            print(part.x.start, part.x.step)          # 1797584400 1/1000: exact start and step, in seconds (Fractions)
            force = part.arrays["force"]              # an ArraySource of the column's type
            print(force.dtype, force.read_range(0, 3))  # float64, whatever the file stores
