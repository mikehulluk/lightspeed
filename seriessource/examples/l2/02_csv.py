"""Level 2 from CSV: every column of a file in one pass.

See doc/seriessource.md section 7.7.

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

    # Columns named by a map of headers; times from a column; every column
    # read as double unless columns= describes it.
    spec = ss.from_csv(folder / "trial-07.csv", {"time": "Time (s)", "force": "Force (N)", "state": "State"},
                       x="time",
                       columns=[ss.Column("time", "double", unit="s"),
                                ss.Column("state", "category", categories={0: "idle", 3: "running", 7: "fault"})],
                       status={"force": "Force OK"})       # codes: ss.VALID_ABSENT, 0 valid, 1 absent

    table = spec.tables[0]
    print(table.x, table.columns["time"].unit)         # time s: elapsed seconds, stored in the file
    print([(c.name, c.dtype) for c in table.columns])  # [('time', 'double'), ('force', 'double'), ('state', 'category')]
    print(table.columns["state"].categories)           # {0: 'idle', 3: 'running', 7: 'fault'}

    with spec.open() as recording:
        print(recording.column("time").read(0, 4))          # [0.    0.01  0.025 0.03 ]
        print(recording.column("force").read(0, 4))         # [1.5 1.7 nan 2.1]
        print(recording.column("state").read(0, 4))         # [0 3 3 7]: codes; labels are the column's
        print(recording.column("force").status.read(0, 4))  # [0 0 1 0]
        # The CSV is read and split once for all four columns.

    # Types are never guessed: a cell that does not parse raises, naming its line.
    (folder / "bad.csv").write_text("t,v\n0,1\n1,oops\n")
    with ss.from_csv(folder / "bad.csv", x="t", columns=[ss.Column("t", "double", unit="s")]).open() as recording:
        try:
            recording.column("v").read()
        except ss.SourceChangedError as error:
            print("raised:", error)                    # ... bad.csv, line 3, column 'v': 'oops' is not a number
