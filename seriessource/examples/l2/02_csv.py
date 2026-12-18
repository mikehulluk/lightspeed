"""Level 2 from CSV: every column of a file in one pass.

PLANNED INTERFACE (step 3, doc/seriessource.md section 7.7): not built yet.

Run: uv run python examples/l2/02_csv.py
"""

import tempfile
from pathlib import Path

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    (folder / "trial-07.csv").write_text(
        "Time (s),Force (N),State,Force OK\n"
        "0.000,1.5,0,0\n"
        "0.010,1.7,3,0\n"
        "0.025,,3,1\n"           # no force here: its status says why
        "0.030,2.1,7,0\n")

    # Times from a column; every other column read as double unless typed.
    spec = ss.from_csv(folder / "trial-07.csv", time="Time (s)", unit="s",
                       categories={"State": {0: "idle", 3: "running", 7: "fault"}},
                       status={"Force (N)": "Force OK"})       # codes: ss.VALID_INVALID, 0 valid, 1 invalid
    spec = spec.renamed({"Time (s)": "time", "Force (N)": "force", "State": "state"})

    table = spec.tables[0]
    print(table.index)                                 # IrregularTime(column='time', unit='s', start='0 s')
    print([(c.name, c.dtype) for c in table.columns])  # [('time', 'double'), ('force', 'double'), ('state', 'category')]
    print(table.columns["state"].categories)           # {0: 'idle', 3: 'running', 7: 'fault'}

    with spec.open() as recording:
        piece = next(recording.table_of("force").pieces())
        print(piece.arrays["time"].read_range(0, 4))   # [0.    0.01  0.025 0.03 ]
        print(piece.arrays["force"].read_range(0, 4))  # [1.5 1.7 nan 2.1]
        print(piece.arrays["state"].read_range(0, 4))  # [0 3 3 7]: codes; labels are the column's
        print(piece.status["force"].read_range(0, 4))  # [0 0 1 0]
        # The CSV is read and split once for all four columns.

    # Types are never guessed: a cell that does not parse raises, naming its line.
    (folder / "bad.csv").write_text("t,v\n0,1\n1,oops\n")
    with ss.from_csv(folder / "bad.csv", time="t", unit="s").open() as recording:
        piece = next(recording.table_of("v").pieces())
        try:
            piece.arrays["v"].read_range(0, 2)
        except ss.SourceChangedError as error:
            print("raised:", error)                    # ... bad.csv, line 3, column 'v': 'oops' is not a double
