"""Level 2: only the rows added since last time.

PLANNED INTERFACE (step 3, doc/seriessource.md section 10): not built yet.
Level 3 (templates, `follow`) does this for a folder or a growing file;
`after` is the piece of it level 2 gives.

Run: uv run --with h5py python examples/l2/06_after.py
"""

import tempfile
from pathlib import Path

import h5py
import numpy as np

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "log.npy"
    np.save(path, np.arange(100_000, dtype=np.float64))
    yesterday = ss.from_npy(path, step="1 ms").checked()

    np.save(path, np.arange(150_000, dtype=np.float64))     # the logger wrote 50,000 more rows
    today = ss.from_npy(path, step="1 ms").checked()

    new = today.after(yesterday)       # raises unless yesterday's rows are still there, unchanged
    with new.open() as recording:
        piece = next(recording.table_of("log").pieces())
        print(piece.positions)                         # (100000, 150000): positions carry on
        print(piece.index.first)                       # 100 (seconds, elapsed): 100,000 × 1 ms after "0 s", as in today
        print(piece.arrays["log"].read_range(0, 3))    # [100000. 100001. 100002.]

    # If earlier rows were rewritten, after() says so rather than skip them.
    data = np.arange(150_000, dtype=np.float64)
    data[10] = -1
    np.save(path, data)
    try:
        ss.from_npy(path, step="1 ms").checked().after(yesterday)
    except ss.SourceRewrittenError as error:
        print("raised:", error)
