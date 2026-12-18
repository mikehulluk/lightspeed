"""Level 2 by hand: tables, columns, parts, and the x column.

PROPOSAL (not built yet): the index is replaced by a column named `x`.

A table may name one of its columns as `x`: what its rows are ordered along
(time, frequency, depth...). Any array may be a range, `start + n × step`,
instead of data in a file, so evenly spaced times are a column with nothing
stored. Each part gives its own arrays, so each part has its own range.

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

    T0 = "2026-12-18T09:00:00Z"
    spec = ss.RecordingSpec(
        id="rig",
        title="Rig, 18 December",
        tables=[
            ss.Table("fast", x="time",
                     columns=[ss.Column("time", "datetime"),
                              ss.Column("force", "double", unit="N")],
                     parts=[ss.Part(arrays={"time": ss.Range(T0, "1 ms"), "force": force("a.h5")}),
                            # Straight after a.h5: row 3,600 of the same range, so
                            # its times are exact whatever the step.
                            ss.Part(arrays={"time": ss.Range(T0, "1 ms", start_row=3_600),
                                            "force": force("b.h5")}),
                            # After a pause.
                            ss.Part(arrays={"time": ss.Range("2026-12-18T09:10:00Z", "1 ms"),
                                            "force": force("c.h5")})]),
            ss.Table("slow", x="time_slow",
                     columns=[ss.Column("time_slow", "datetime"),
                              ss.Column("temperature", "double", unit="degC")],
                     parts=[ss.Part(arrays={"time_slow": ss.Range(T0, "1 s"),
                                            "temperature": ss.Npy(folder / "temp.npy")})]),
        ])

    # A range is a column like any other: read it and you get its values.
    with spec.open() as recording:
        for part in recording.table_of("force").parts():
            print(part.positions, part.x.read_range(0, 1), part.joins_previous)
        # (0, 3600)     ['2026-12-18T09:00:00.000'] False   (a table's first part)
        # (3600, 7200)  ['2026-12-18T09:00:03.600'] True    (continues exactly)
        # (7200, 8200)  ['2026-12-18T09:10:00.000'] False   (a pause: a break is drawn)

    # As JSON. A range has no file, so nothing is stored or checked for it;
    # its start and step are part of the spec's identity.
    print(json.dumps(spec.to_json(base=folder)["tables"][0]["parts"][1], indent=1))
    # {"arrays": {"time": {"kind": "range", "start": "2026-12-18T09:00:00Z", "step": "1 ms", "startRow": 3600},
    #             "force": {"kind": "hdf5", "file": {"kind": "path", "path": "b.h5"}, "dataset": "/force"}}}

    # x never decreases, within a part or from one part to the next: parts
    # that overlap raise.
    try:
        ss.RecordingSpec(id="bad", tables=[ss.Table(
            "t", x="time", columns=[ss.Column("time", "datetime"), ss.Column("force", "double")],
            parts=[ss.Part(arrays={"time": ss.Range(T0, "1 ms"), "force": force("a.h5")}),
                   ss.Part(arrays={"time": ss.Range(T0, "1 ms"), "force": force("b.h5")})])]).checked()
    except ss.SpecError as error:
        print("raised:", error)                        # table 't': part 1 begins before part 0 ends
