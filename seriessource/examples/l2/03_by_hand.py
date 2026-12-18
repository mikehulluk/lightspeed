"""Level 2 by hand: tables, columns, parts, and where each part is in time.

PLANNED INTERFACE (step 3, doc/seriessource.md sections 7.1-7.3): not built yet.

Two tables sampled at different rates; the fast one in three parts: a
first file, a second straight after it, and a third after a pause.

Run: uv run --with h5py python examples/l2/03_by_hand.py
"""

import json
import tempfile
from pathlib import Path

import h5py
import numpy as np

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    for name, rows in (("a.h5", 3_600), ("b.h5", 3_600), ("c.h5", 1_000)):
        with h5py.File(folder / name, "w") as f:
            f["force"] = np.random.default_rng(0).normal(size=rows)
    np.save(folder / "temp.npy", np.linspace(20, 21, 8))

    def force(name):
        return ss.Hdf5(folder / name, "/force")

    spec = ss.RecordingSpec(
        id="rig",
        title="Rig, 18 December",
        tables=[
            ss.Table("fast",
                     index=ss.RegularTime(start="2026-12-18T09:00:00Z", step="1 ms"),
                     columns=[ss.Column("force", "double", unit="N")],
                     parts=[ss.Part(arrays={"force": force("a.h5")}),
                            ss.Part(arrays={"force": force("b.h5")}, start_row=3_600),   # straight after a.h5
                            ss.Part(arrays={"force": force("c.h5")},                     # after a pause
                                    start="2026-12-18T09:10:00Z")]),
            ss.Table("slow",
                     index=ss.RegularTime(start="2026-12-18T09:00:00Z", step="1 s"),
                     columns=[ss.Column("temperature", "double", unit="degC")],
                     parts=[ss.Part(arrays={"temperature": ss.Npy(folder / "temp.npy")})]),
        ])

    # Column names are unique across the recording, so a column is found by name.
    with spec.open() as recording:
        for piece in recording.table_of("force").pieces():
            print(piece.positions, piece.index.first)
        # (0, 3600)     1797584400          09:00:00
        # (3600, 7200)  8987922018/5        09:00:03.6: start + 3600 × 1 ms, exact
        # (7200, 8200)  1797585000          09:10:00

    # The same spec as JSON, paths relative to the folder it is saved in.
    print(json.dumps(spec.to_json(base=folder), indent=1)[:600])

    # Overlapping parts raise: a second part with neither start nor startRow
    # begins at row 0 again.
    try:
        ss.RecordingSpec(id="bad", tables=[ss.Table(
            "t", index=ss.RegularTime(start="0 s", step="1 ms"), columns=[ss.Column("force", "double")],
            parts=[ss.Part(arrays={"force": force("a.h5")}, row_count=3_600),
                   ss.Part(arrays={"force": force("b.h5")}, row_count=3_600)])])
    except ss.SpecError as error:
        print("raised:", error)                        # parts 0 and 1 of table t overlap
