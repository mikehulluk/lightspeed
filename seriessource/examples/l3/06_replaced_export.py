"""Level 3: a nightly export another tool rewrites in full.

PLANNED INTERFACE (step 4, doc/seriessource.md section 11.2): not built yet.

updates="replace": the file may change in any way. Each scan re-hashes every
block; if anything changed, a follower starts from scratch with the whole
spec (`new.reason == "replaced"`), and otherwise gets nothing new.

Run: uv run python examples/l3/06_replaced_export.py
"""

import tempfile
from pathlib import Path

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    export = folder / "daily.csv"
    export.write_text("day,sales\n2024-03-01,5\n2024-03-02,7\n")
    template = ss.RecordingSpecTemplate(
        files=ss.Glob(export), updates="replace", id="sales",
        tables=[ss.TableTemplate(
            "t", index=ss.IrregularCalendar(column="day"),
            columns=[ss.Column("day", "calendarPeriod"), ss.Column("sales", "integer")],
            part=ss.Part(arrays={"day": ss.CsvColumn(ss.FILE, "day"), "sales": ss.CsvColumn(ss.FILE, "sales")}))])

    state = folder / "report.state.json"
    for night, text in enumerate(["day,sales\n2024-03-01,5\n2024-03-02,7\n",          # first
                                  "day,sales\n2024-03-01,5\n2024-03-02,7\n",          # unchanged
                                  "day,sales\n2024-03-01,6\n2024-03-02,7\n2024-03-03,4\n"]):  # corrected and extended
        export.write_text(text)
        with template.follow(state=state) as new:
            rows = sum(part.row_count for table in new.spec.tables for part in table.parts)
            print(f"night {night}: from scratch {new.from_scratch} ({new.reason}), {rows} rows to read")
    # night 0: from scratch True (first), 2 rows to read
    # night 1: from scratch False (None), 0 rows to read
    # night 2: from scratch True (replaced), 3 rows to read
