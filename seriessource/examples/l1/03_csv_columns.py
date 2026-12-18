"""Read CSV columns in place: as text, or parsed as a type.

Run: uv run python examples/l1/03_csv_columns.py
"""

import tempfile
from pathlib import Path

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "trial-07.csv"
    path.write_text(
        "Time (s),Force (N),State,Note,When\n"
        "0.0,1.25,idle,,2026-12-18T09:00:00Z\n"
        "0.5,,run,\"said \"\"go\"\", then ran\",2026-12-18T09:00:00.5Z\n"
        "1.0,-3e2,run,\"two\nlines\",2026-12-18T10:00:01+01:00\n"
    )

    # A column opens as the text it holds...
    with ss.CsvColumn(path, "Note").open() as text:
        print("Note:", list(text.read_strings(0, 3)))  # an empty cell is None (no value)

    # ...or parsed as a type. An empty cell in a double column is NaN.
    with ss.CsvColumn(path, "Force (N)").open("double") as force:
        print("Force:", force.read_range(0, 3))
    with ss.CsvColumn(path, "When").open("datetime") as when:
        print("When:", when.read_range(0, 3))

    # Integers with gaps need nullable=True, and come back as floats with NaN.
    gaps = Path(folder) / "gaps.csv"
    gaps.write_text("count,site\n1,A\n,B\n3,C\n")
    try:
        ss.CsvColumn(gaps, "count").open("integer").read_range(0, 3)
    except ss.SourceChangedError as error:
        print("integer with a gap raises:", error)
    with ss.CsvColumn(gaps, "count").open("integer", nullable=True) as count:
        print("nullable integer:", count.read_range(0, 3))

    # A cell that does not parse raises, naming its line and column.
    try:
        ss.CsvColumn(path, "State").open("double").read_range(0, 3)
    except ss.SourceChangedError as error:
        print("text as double raises:", error)
