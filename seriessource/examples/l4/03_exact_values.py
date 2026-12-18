"""Level 4: values read back exactly, or the writer refuses them.

Built in step 7 (doc/seriessource.md sections 7.1 and 12.4).

Every value written reads back as it was: float64 and float32 numbers,
NaN and infinities, date-times to the nanosecond. What could be read back
wrongly is refused when written, not found later: a date-time without a
time zone, no value in a column that is not nullable, a value a column's
type cannot hold.

Run: uv run --with h5py python examples/l4/03_exact_values.py
"""

import datetime
import tempfile
from pathlib import Path

import numpy as np

import seriessource as ss


def column(spec, name):
    """Every value of a column, through all its parts."""
    with spec.open() as recording:
        parts = [p.arrays[name].read_range(0, p.row_count) for p in recording.table_of(name).parts()]
    return np.concatenate(parts)


rng = np.random.default_rng(7)
values = rng.standard_normal(1000) * 10.0 ** rng.integers(-300, 300, 1000)
values[:3] = [np.nan, np.inf, -np.inf]

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    for name in ("exact.h5", "exact.csv"):
        with ss.RecordingWriter(folder / name) as out:
            out.table("t", columns=[ss.Column("v", "double")])     # no index: rows by number
            out.write("t", {"v": values})
        back = column(out.spec, "v")
        print(name, np.array_equal(back, values, equal_nan=True))   # exact.h5 True, then exact.csv True

    columns = [ss.Column("when", "datetime"), ss.Column("count", "integer")]

    def write(rows):
        with ss.RecordingWriter(folder / "refused.csv") as out:
            out.table("t", columns=columns)
            out.write("t", rows)

    # A date-time without a time zone is not a moment: refused, never taken as UTC.
    try:
        write({"when": [datetime.datetime(2026, 12, 18, 9, 0)], "count": [1]})
    except ValueError as error:
        print("refused:", error)        # ... has no time zone: give a time zone, or use date

    # No value in a column that does not say it is nullable: refused.
    try:
        write({"when": [datetime.datetime(2026, 12, 18, 9, 0, tzinfo=datetime.timezone.utc)], "count": [None]})
    except ValueError as error:
        print("refused:", error)        # ... has no value, and column 'count' is not nullable
    print(sorted(p.name for p in folder.iterdir()))    # ['exact.csv', 'exact.h5', 'exact.ssrec']
