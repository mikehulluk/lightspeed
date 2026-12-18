"""Read arrays from .npy and raw binary files where they lie.

Run: uv run python examples/l1/01_binary_files.py
"""

import tempfile
from pathlib import Path

import numpy as np

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)

    # A .npy file: its header gives the type and length.
    np.save(folder / "y.npy", np.sin(np.arange(1_000) / 50))
    y = ss.Npy(folder / "y.npy")
    with y.open() as array:
        print("npy:", array.length, "rows of", array.dtype)
        print("  rows 0-4:", array.read_range(0, 5))

    # A raw file of interleaved records: (time i4, x f4, y f4), little-endian.
    records = np.zeros(500, dtype=[("t", "<i4"), ("x", "<f4"), ("y", "<f4")])
    records["t"] = np.arange(500)
    records["x"] = np.arange(500) * 0.5
    (folder / "dump.bin").write_bytes(records.tobytes())
    # Each column is a raw array: its type, where it starts and the bytes between values.
    x = ss.Raw(folder / "dump.bin", "<f4", offset=4, stride=12)
    with x.open() as array:
        print("raw x:", array.length, "rows; rows 0-4:", array.read_range(0, 5))

    # Big-endian data comes back in this machine's byte order.
    (folder / "be.bin").write_bytes(np.arange(4, dtype=">i2").tobytes())
    with ss.Raw(folder / "be.bin", ">i2").open() as array:
        print("big-endian:", array.read_range(0, 4), array.dtype)

    # Only some rows: rows=(start, end).
    with ss.Npy(folder / "y.npy", rows=(100, 110)).open() as array:
        print("rows 100-109:", array.length, "rows")
