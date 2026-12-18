"""Level 2: readings for a whole day or month, on a calendar x.

PROPOSAL (not built yet): calendar options move onto the calendar column.

Run: uv run python examples/l2/07_calendar.py
"""

import tempfile
from pathlib import Path

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    (folder / "monthly.csv").write_text("month,rain (mm)\n2024-01,81.2\n2024-02,60.4\n2024-03,55.0\n")
    (folder / "daily.csv").write_text("value\n3\n5\n8\n")

    # A stored column of periods...
    spec = ss.from_csv(folder / "monthly.csv", x="month", types={"month": "calendarPeriod"})
    print(spec.tables[0].x, spec.tables[0].columns["month"])
    # month Column('month', 'calendarPeriod')

    # ...or evenly spaced periods: a range of periods, with a time zone (on the
    # column) saying where a day begins.
    daily = ss.from_csv(folder / "daily.csv", x_start="2024-03-30", x_step="1 day",
                        time_zone="Europe/London")
    print(daily.tables[0].columns["day"])
    # Column('day', 'date', timeZone='Europe/London')      the x column the helper adds
    with daily.open() as recording:
        print(next(recording.table_of("value").parts()).x.read_range(0, 3))
        # ['2024-03-30' '2024-03-31' '2024-04-01']   (2024-03-31 is 23 hours long in London)

    # In JSON, the part's x array is {"kind": "range", "start": "2024-03-30", "step": "1 day"};
    # renderAnchor and timeZone are the column's.

    # Without a time zone, dates are only dates: drawing on a UTC axis raises,
    # asking for one, rather than assuming UTC.
    print(ss.from_csv(folder / "daily.csv", x_start="2024-03-30", x_step="1 day")
          .tables[0].columns["day"].time_zone)                                     # None
