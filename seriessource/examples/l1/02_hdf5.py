"""Read HDF5 datasets: a 1-D dataset, a column of a 2-D one, a field of a
compound one, and strings.

Needs h5py. Run: uv run --with h5py python examples/l1/02_hdf5.py
"""

import tempfile
from pathlib import Path

import h5py
import numpy as np

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "run.h5"
    events = np.zeros(3, dtype=[("t", "<f8"), ("code", "<i2")])
    events["t"] = [0.5, 1.5, 2.5]
    events["code"] = [3, 0, 7]
    with h5py.File(path, "w") as f:
        f["x"] = np.arange(10.0)
        f["grid"] = np.arange(20.0).reshape(10, 2)
        f["events"] = events
        f["names"] = np.array(["idle", "run", "fault"], dtype=h5py.string_dtype())

    with ss.Hdf5(path, "/x").open() as array:
        print("x:", array.read_range(0, 5))
    with ss.Hdf5(path, "/grid", column=1).open() as array:
        print("grid column 1:", array.read_range(0, 5))
    with ss.Hdf5(path, "/events", field="code").open() as array:
        print("events code:", array.read_range(0, 3))
    with ss.Hdf5(path, "/names").open() as text:  # strings: read_strings
        print("names:", list(text.read_strings(0, 3)))
