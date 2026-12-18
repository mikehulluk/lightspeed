"""Checks: freeze what an array holds, then read the same values every time,
or get an error.

Run: uv run python examples/l1/05_checks.py
"""

import tempfile
from pathlib import Path

import numpy as np

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "log.csv"
    path.write_text("t,x\n" + "".join(f"{i},{i * 0.5}\n" for i in range(100)))

    # checked() reads the file once and returns the spec with its extent
    # (bytes for a CSV, rows for binary files) and block checks.
    spec = ss.CsvColumn(path, "x").checked()
    print("extent (bytes):", spec.byte_range, "blocks:", len(spec.check.blocks))

    # A logger appends: the checked spec still reads its 100 rows.
    with open(path, "a") as handle:
        handle.write("100,50.0\n")
    with spec.open("double") as x:
        print("after an append:", x.length, "rows; last", x.read_range(99, 100))

    # Someone edits a value in place: reading raises rather than give it out.
    path.write_text(path.read_text().replace("3,1.5", "3,9.5"))
    try:
        with spec.open("double") as x:
            x.read_range(0, 10)
    except ss.SourceChangedError as error:
        print("after an edit:", error)

    # The same for binary files: checks hash the values.
    npy = Path(folder) / "y.npy"
    np.save(npy, np.arange(10.0))
    y = ss.Npy(npy).checked()
    np.save(npy, np.arange(10.0) * 2)
    try:
        y.open().read_range(0, 1)
    except ss.SourceChangedError as error:
        print("binary edit:", error)

    # A checked spec's identity is what it holds, not where it is: a copy
    # elsewhere has the same identity.
    np.save(npy, np.arange(10.0))
    copy = Path(folder) / "copy.npy"
    copy.write_bytes(npy.read_bytes())
    print("same identity for a copy:", ss.Npy(npy).checked().identity() == ss.Npy(copy).checked().identity())
