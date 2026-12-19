"""Level 4: write a CSV, with its spec beside it as an .ssrec.

Built in step 7 (doc/seriessource.md section 12.4).

The CSV options are the reader's format (a delimiter, decimal commas, a
row of units), so the spec the writer gives reads exactly what it wrote.
A CSV holds one table; its spec is written beside it, `run.ssrec` for
`run.csv`.

Run: uv run python examples/l4/02_write_csv.py
"""

import tempfile
from pathlib import Path

import numpy as np

import seriessource as ss


def column(spec, name):
    """Every value of a column, through all its parts."""
    with spec.open() as recording:
        parts = [p.arrays[name].read_range(0, p.row_count) for p in recording.table_of(name).parts()]
    return np.concatenate(parts)


with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    times = np.array(["2026-12-18T09:00:00.000000001", "2026-12-18T09:00:00.5", "2026-12-18T09:00:02"],
                     dtype="datetime64[ns]")                  # numpy date-times are UTC
    with ss.RecordingWriter(folder / "run.csv", csv=ss.CsvOptions(delimiter=";", decimal=",", units_row=True)) as out:
        out.table("t", x="time",                              # x: a column written like any other
                  columns=[ss.Column("time", "datetime"), ss.Column("force", "double", unit="N"),
                           ss.Column("note", "text", nullable=True)])
        out.write("t", {"time": times, "force": [0.1, float("nan"), -2.5e-300], "note": ["ok; fine", "", None]})

    print((folder / "run.csv").read_text())
    # time;force;note
    # ;N;
    # 2026-12-18T09:00:00.000000001Z;0,1;"ok; fine"
    # 2026-12-18T09:00:00.5Z;;""
    # 2026-12-18T09:00:02Z;-2,5e-300;

    spec = ss.load(folder / "run.ssrec")
    print(spec == out.spec)                                    # True
    print(column(spec, "note").tolist())                  # ['ok; fine', '', None]: empty text and no value differ
    print(column(spec, "time")[0])                        # 2026-12-18T09:00:00.000000001
