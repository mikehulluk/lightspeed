"""Level 2: data that is not a time series.

`x` is whatever the rows are ordered along; a table without `x` is just
rows. What makes an axis a time axis is the x column's type and unit:

  x column                        axis
  datetime                        moments (UTC)
  date, calendarPeriod            calendar periods
  double/integer with a time unit elapsed time ("s", "ms", ...)
  double/integer, any other unit  numbers (Hz, m, ...)
  none                            row number

Run: uv run python examples/l2/09_not_time_series.py
"""

import tempfile
from pathlib import Path

import numpy as np

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)

    # 1. A spectrum: power at evenly spaced frequencies. x is a range of numbers.
    np.save(folder / "psd.npy", np.random.default_rng(0).random(2_049))
    spectrum = ss.Table("spectrum", x="frequency",
                        columns=[ss.Column("frequency", "double", unit="Hz"),
                                 ss.Column("power", "double", unit="V2/Hz")],
                        parts=[ss.Part(arrays={"frequency": ss.Range(0, "0.5"),     # 0, 0.5, 1.0 ... Hz
                                               "power": ss.Npy(folder / "psd.npy")})])

    # 2. A depth profile: readings at measured depths. x is stored.
    (folder / "core.csv").write_text("depth (m),density\n0.00,1.21\n0.13,1.35\n0.31,1.52\n0.40,1.49\n")
    core = ss.from_csv(folder / "core.csv", x="depth (m)", columns=[ss.Column("depth (m)", "double", unit="m")])

    # 3. A summary: one row per trial, nothing to order by. No x.
    (folder / "summary.csv").write_text("trial,outcome,peak (N)\n1,pass,12.5\n2,fail,3.1\n3,pass,11.9\n")
    summary = ss.from_csv(folder / "summary.csv",
                          columns=[ss.Column("trial", "integer"), ss.Column("outcome", "category")])
    print(summary.tables[0].x)                           # None: rows by position

    # 4. A hysteresis loop: strain against stress, which goes up then down.
    # x must never decrease, so a loop has no x: a plot chooses stress as its
    # x axis, as it would any column.
    (folder / "loop.csv").write_text("stress,strain\n0,0\n10,0.1\n20,0.25\n10,0.2\n0,0.08\n")
    loop = ss.from_csv(folder / "loop.csv")

    # 5. Elapsed time: trials that each count seconds from 0. A number with a
    # time unit is elapsed time; no moment is needed...
    (folder / "trial.csv").write_text("t (s),force\n0.00,1.5\n0.01,1.7\n0.03,2.1\n")
    trial = ss.from_csv(folder / "trial.csv", x="t (s)", columns=[ss.Column("t (s)", "double", unit="s")])

    # ...and when each trial's moment is known, its numbers become datetimes:
    # the array says what they count, and from when.
    on_the_clock = ss.Table("trials", x="time",
                            columns=[ss.Column("time", "datetime"), ss.Column("force", "double")],
                            parts=[ss.Part(arrays={
                                "time": ss.Csv(folder / "trial.csv", "t (s)", unit="s",
                                               origin="2026-12-18T09:00:00Z"),
                                "force": ss.Csv(folder / "trial.csv", "force")})])

    spec = ss.RecordingSpec(id="lab", tables=[spectrum, on_the_clock])
    with spec.open() as recording:
        print(recording.column("frequency").read(0, 3))   # [0.  0.5 1. ]
        print(recording.column("time").read(0, 3))
        # ['2026-12-18T09:00:00.000000000' '2026-12-18T09:00:00.010000000' '2026-12-18T09:00:00.030000000']

    # Not covered, as now: 2-D data (images, a spectrogram as one matrix).
    # A column is one value per row; a multichannel dataset gives one column
    # per channel (ss.Hdf5(path, "/data", column=3)).
