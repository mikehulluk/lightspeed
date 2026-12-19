"""Level 4: two tables in one HDF5 file, compressed.

Built in step 7 (doc/seriessource.md section 12.3).

Each column is a 1-D dataset `/<table>/<column>`, readable alone by any
HDF5 tool, in chunks of 65,536 rows (one check block). gzip with the
shuffle filter, if asked for, changes the file, never the spec's checks:
they hash values.

Run: uv run --with h5py python examples/l4/07_tables_and_gzip.py
"""

import tempfile
from pathlib import Path

import h5py
import numpy as np

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    slow = np.repeat(np.arange(100.0), 10)
    specs = {}
    for name, options in (("plain.h5", None), ("small.h5", ss.Hdf5Options(compression="gzip", level=4))):
        with ss.RecordingWriter(folder / name, hdf5=options) as out:
            # Column names are unique across a recording: each table's x is named.
            out.table("fast", x=ss.Range(0, "0.001"), x_name="fast_time", columns=[ss.Column("x", "double")])
            out.table("slow", x=ss.Range(0, 1), x_name="slow_time", columns=[ss.Column("temperature", "double")])
            out.write("fast", {"x": np.repeat(np.arange(1000.0), 100)})
            out.write("slow", {"temperature": slow})
        specs[name] = out.spec

    with h5py.File(folder / "small.h5") as f:
        print(sorted(f), f["fast/x"].compression, f["fast/x"].chunks)   # ['fast', 'seriessource.json', 'slow'] gzip (65536,)
    print((folder / "small.h5").stat().st_size < (folder / "plain.h5").stat().st_size)   # True
    print(specs["plain.h5"].data_sha256() == specs["small.h5"].data_sha256())                  # True: same values
