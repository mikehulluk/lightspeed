"""Level 2: readings for a whole day or month, on a calendar index.

See doc/seriessource.md section 7.2.

Run: uv run python examples/l2/07_calendar.py
"""

import tempfile
from pathlib import Path

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    (folder / "monthly.csv").write_text("month,rain (mm)\n2024-01,81.2\n2024-02,60.4\n2024-03,55.0\n")
    (folder / "daily.csv").write_text("value\n3\n5\n8\n")

    # A column of periods...
    spec = ss.from_csv(folder / "monthly.csv", time="month", types={"month": "calendarPeriod"})
    print(spec.tables[0].index)        # IrregularCalendar(column='month')

    # ...or evenly spaced periods, with a time zone saying where a day begins.
    daily = ss.from_csv(folder / "daily.csv", step="1 day", start="2024-03-30", time_zone="Europe/London")
    with daily.open() as recording:
        part = next(recording.table_of("value").parts())
        print(part.index.first, part.index.step)       # 2024-03-30 1 (a step of one day)
        # 2024-03-31 is 23 hours long in London (clocks go forward).

    # Without a time zone, dates are only dates: drawing on a UTC axis raises,
    # asking for one, rather than assuming UTC.
    print(ss.from_csv(folder / "daily.csv", step="1 day", start="2024-03-30").tables[0].index.time_zone)  # None
