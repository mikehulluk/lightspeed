"""Level 2: only the rows added since last time.

See doc/seriessource.md section 10.
Level 3 (templates, `follow`) does this for a folder or a growing file;
`after` is what level 2 gives towards it.

Run: uv run python examples/l2/06_after.py
"""

import tempfile
from pathlib import Path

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
        part = next(recording.table_of("log").parts())
        print(part.positions)                         # (100000, 150000): positions carry on
        print(part.x.start)                           # 100 (seconds, elapsed): 100,000 × 1 ms after 0, as in today
        print(new.tables[0].parts[0].arrays["time"])  # Range(start='0', step='0.001', start_row=100000)
        print(part.arrays["log"].read_range(0, 3))    # [100000. 100001. 100002.]

    # If earlier rows were rewritten, after() says so rather than skip them.
    data = np.arange(150_000, dtype=np.float64)
    data[10] = -1
    np.save(path, data)
    try:
        ss.from_npy(path, step="1 ms").checked().after(yesterday)
    except ss.SourceRewrittenError as error:
        print("raised:", error)
