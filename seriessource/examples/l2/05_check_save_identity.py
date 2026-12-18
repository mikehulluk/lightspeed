"""Level 2: freeze a spec with checks, save it, and identify what it holds.

PLANNED INTERFACE (step 3, doc/seriessource.md section 7.5): not built yet.

Run: uv run --with h5py python examples/l2/05_check_save_identity.py
"""

import shutil
import tempfile
from pathlib import Path

import h5py
import numpy as np

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    (folder / "lab").mkdir()
    with h5py.File(folder / "lab" / "run.h5", "w") as f:
        f["force"] = np.arange(200_000, dtype=np.float32)

    # checked() hashes every block and writes rowCount: from now on the same
    # values are read every time, or reading raises.
    spec = ss.from_hdf5(folder / "lab" / "run.h5", "/force", step="1 ms", units={"force": "mN"}).checked()
    spec.save(folder / "lab" / "run.recording.json")   # written in one step; paths relative

    data = spec.identity()            # dataSha256: what the values are, never where
    print(data)

    # A unit is not part of the identity: correcting one does not make caches stale.
    relabelled = ss.from_hdf5(folder / "lab" / "run.h5", "/force", step="1 ms", units={"force": "N"})
    print(relabelled.checked().identity() == data)     # True

    # Move the folder: loaded again, same identity (and same contentSha256,
    # since paths are saved relative).
    shutil.move(folder / "lab", folder / "archive")
    moved = ss.load(folder / "archive" / "run.recording.json")
    print(moved.identity() == data)                                       # True
    print(moved.content_sha256() == spec.content_sha256(base=folder / "lab"))  # True

    # Change a value: the next read of that block raises.
    with h5py.File(folder / "archive" / "run.h5", "a") as f:
        f["force"][70_000] = -1
    with moved.open() as recording:
        force = next(recording.table_of("force").pieces()).arrays["force"]
        print(force.read_range(0, 10))                  # block 0 is fine
        try:
            force.read_range(70_000, 70_010)
        except ss.SourceChangedError as error:
            print("raised:", error)                     # ... block 1 does not match its check
