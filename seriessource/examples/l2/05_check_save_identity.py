"""Level 2: freeze a spec with checks, save it, and identify what it holds.

See doc/seriessource.md section 7.5.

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
    spec = ss.from_hdf5(folder / "lab" / "run.h5", "/force", step="1 ms",
                        columns=[ss.Column("force", "double", unit="mN")]).checked()
    spec.save(folder / "lab" / "run.ssrec")   # written in one step; paths relative

    data = spec.data_sha256()            # dataSha256: what the values are, never where
    print(data)

    # A unit is not part of the identity: correcting one does not make caches stale.
    relabelled = ss.from_hdf5(folder / "lab" / "run.h5", "/force", step="1 ms",
                              columns=[ss.Column("force", "double", unit="N")])
    print(relabelled.checked().data_sha256() == data)     # True

    # Move the folder: loaded again, same identity, and the same
    # contentSha256 (which leaves out where the files are).
    shutil.move(folder / "lab", folder / "archive")
    moved = ss.load(folder / "archive" / "run.ssrec")
    print(moved.data_sha256() == data)                                       # True
    print(moved.content_sha256() == spec.content_sha256())                # True

    # Change a value: the next read of that block raises.
    with h5py.File(folder / "archive" / "run.h5", "a") as f:
        f["force"][70_000] = -1
    with moved.open() as recording:
        force = recording.column("force")
        print(force.read(0, 10))                  # block 0 is fine
        try:
            force.read(70_000, 70_010)
        except ss.SourceChangedError as error:
            print("raised:", error)                     # ... block 1 does not match its check
