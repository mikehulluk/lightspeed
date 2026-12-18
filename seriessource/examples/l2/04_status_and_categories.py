"""Level 2: status codes (is a row good?) and categories (what a code means).

PLANNED INTERFACE (step 3, doc/seriessource.md sections 7.1, 7.6): not built yet.

Run: uv run --with h5py python examples/l2/04_status_and_categories.py
"""

import tempfile
from pathlib import Path

import h5py
import numpy as np

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    with h5py.File(folder / "run.h5", "w") as f:
        f["force"] = np.array([1.0, 1.2, 99.0, 1.1, np.nan])
        f["force_status"] = np.array([0, 0, 2, 0, 1], dtype=np.uint8)
        f["state"] = np.array([0, 3, 3, 7, 0], dtype=np.int8)

    # The recording says once what its status codes mean.
    codes = [ss.StatusCode(0, "valid", label="ok"),
             ss.StatusCode(1, "absent", label="dropout", marker="cross", color="red"),
             ss.StatusCode(2, "absent", label="saturated", marker="triangle", color="orange")]
    spec = ss.from_hdf5(folder / "run.h5", ["/force", "/state"], step="10 ms",
                        status={"force": "/force_status"}, codes=codes,
                        categories={"state": {0: "idle", 3: "running", 7: "fault"}})

    with spec.open() as recording:
        piece = next(recording.table_of("force").pieces())
        print(piece.arrays["force"].read_range(0, 5))   # [ 1.   1.2 99.   1.1  nan]
        print(piece.status["force"].read_range(0, 5))   # [0 0 2 0 1]: rows 2 and 4 are missing, and why
        print(piece.arrays["state"].read_range(0, 5))   # [0 3 3 7 0]
        print(spec.tables[0].columns["state"].categories[7])  # fault

    # A code not declared raises when read, naming the row; so does a
    # category code not listed.
    with h5py.File(folder / "run.h5", "a") as f:
        f["force_status"][1] = 5
    with spec.open() as recording:
        piece = next(recording.table_of("force").pieces())
        try:
            piece.status["force"].read_range(0, 5)
        except ss.SourceChangedError as error:
            print("raised:", error)                     # ... row 1: status code 5 is not declared

    # Without codes= a helper uses ss.VALID_INVALID: 0 valid, 1 absent ("invalid").
    print(ss.VALID_INVALID)
