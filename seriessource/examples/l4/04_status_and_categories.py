"""Level 4: status codes and categories, written.

Built in step 7 (doc/seriessource.md sections 7.1, 7.6 and 12.3).

A table names the columns that carry status codes; rows written without
`status=` get the first code meaning valid. A category column with
categories is stored as its codes, and may be written as codes or labels.

Run: uv run --with h5py python examples/l4/04_status_and_categories.py
"""

import tempfile
from pathlib import Path


import seriessource as ss


codes = (ss.StatusCode(0, "valid", label="ok"), ss.StatusCode(9, "absent", label="dropout", marker="cross"))

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    with ss.RecordingWriter(folder / "run.h5", status_codes=codes) as out:
        out.table("t", x=ss.Range(0, 1), x_name="seconds",
                  columns=[ss.Column("seconds", "double", unit="s"), ss.Column("force", "double"),
                           ss.Column("state", "category", categories={0: "idle", 3: "running"})],
                  status=["force"])
        out.write("t", {"force": [1.0, 2.0], "state": ["idle", "running"]})            # status: all ok
        out.write("t", {"force": [0.0, 4.0], "state": [3, 0]}, status={"force": [9, 0]})

    with out.spec.open() as recording:
        print(recording.column("force").status.read().tolist())   # [0, 0, 9, 0]
        print(recording.column("state").read().tolist())          # [0, 3, 3, 0]: codes; labels are the column's
    print(out.spec.column("state").categories)                  # {0: 'idle', 3: 'running'}

    try:
        with ss.RecordingWriter(folder / "bad.h5", status_codes=codes) as out:
            out.table("t", columns=[ss.Column("state", "category", categories={0: "idle"})])
            out.write("t", {"state": ["stopped"]})
    except ValueError as error:
        print("refused:", error)        # 'stopped' is not one of column 'state''s categories
