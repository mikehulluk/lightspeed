"""From numpy arrays in memory to specs.

A spec always names a file, so it says where its values are and reads the
same ones every time. An array that is only in memory is written to a file
first, in a format a spec reads in place: no conversion when it is read.

Run: uv run python examples/l1/07_numpy_arrays.py
"""

import tempfile
from pathlib import Path

import numpy as np

import seriessource as ss

rng = np.random.default_rng(0)
force = rng.normal(size=100_000).astype(np.float32)
state = rng.integers(0, 3, size=100_000).astype(np.uint8)
times = np.arange(100_000) / 1000.0

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)

    # 1. One array: np.save, then a .npy spec.
    np.save(folder / "force.npy", force)
    spec = ss.Npy(folder / "force.npy").checked()
    with spec.open() as array:
        assert np.array_equal(array.read_range(0, array.length), force)
        print("npy:", array.length, "rows of", array.dtype, "- same values back")

    # 2. Several arrays in one file: a structured array written with tofile,
    #    each field a raw spec with its offset and stride.
    records = np.zeros(len(times), dtype=[("t", "<f8"), ("force", "<f4"), ("state", "u1")])
    records["t"], records["force"], records["state"] = times, force, state
    records.tofile(folder / "run.bin")
    stride = records.dtype.itemsize
    columns = {name: ss.Raw(folder / "run.bin", records.dtype[name].str,
                            offset=records.dtype.fields[name][1], stride=stride).checked()
               for name in records.dtype.names}
    for name, column in columns.items():
        with column.open() as array:
            assert np.array_equal(array.read_range(0, array.length), records[name])
    print("raw:", ", ".join(f"{name} {spec.dtype} at byte {spec.offset or 0}" for name, spec in columns.items()))

    # 3. A memory map: a large array written as it is computed, then read.
    big = np.lib.format.open_memmap(folder / "big.npy", mode="w+", dtype=np.float64, shape=(1_000_000,))
    for start in range(0, len(big), 250_000):
        big[start:start + 250_000] = np.arange(start, start + 250_000) * 0.5
    big.flush()
    del big
    with ss.Npy(folder / "big.npy").checked().open() as array:
        print("memmap:", array.length, "rows; row 999,999 is", array.read_range(999_999, 1_000_000)[0])

    # 4. Without writing a file there is no spec: a spec in memory would not
    #    say where its values are, so nothing else could read it or check it.
