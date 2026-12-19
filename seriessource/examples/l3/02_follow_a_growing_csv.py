"""Level 3: follow a CSV a logger appends to, reading only new rows.

Built in step 4 (doc/seriessource.md sections 9 and 11).

`template.follow(state=path)` scans, gives only the rows since the last run
(`new.spec`), and saves how far it got at `path`, only if the block did not
raise. The state belongs to the output it describes: keep them together, and
delete both to start again.

Run: uv run python examples/l3/02_follow_a_growing_csv.py
"""

import tempfile
from pathlib import Path

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    log = folder / "run.csv"
    log.write_text("Time (s),Force (N)\n")

    template = ss.RecordingSpecTemplate(
        files=ss.Glob(log), updates="append", id="rig",     # append: the file only grows
        tables=[ss.TableTemplate(
            "t", x="time",
            columns=[ss.Column("time", "datetime"), ss.Column("force", "double", unit="N")],
            # The file's seconds, counted from a known moment, are datetimes.
            part=ss.Part(arrays={"time": ss.Csv(ss.FILE, "Time (s)", unit="s", origin="2026-12-18T09:00:00Z"),
                                 "force": ss.Csv(ss.FILE, "Force (N)")}))])

    total = 0.0
    state = folder / "sum.ssfollow"                       # beside the output it describes
    for run, rows in enumerate([range(0, 3), range(3, 5), range(5, 9)]):
        with open(log, "a") as out:                         # the logger writes more
            out.writelines(f"{i * 0.1:.1f},{i}\n" for i in rows)
        with template.follow(state=state) as new:
            if new.from_scratch:
                total = 0.0
            with new.spec.open() as recording:
                for part in recording.table_of("force").parts():
                    total += part.arrays["force"].read(0, part.row_count).sum()
                    print(f"run {run}: rows {part.positions}, reason {new.reason}")
        print(f"   total so far {total}")
    # run 0: rows (0, 3), reason first
    # run 1: rows (3, 5), reason None
    # run 2: rows (5, 9), reason None
    # total so far 36.0

    # Scanning in steps gives the same spec as one scan from scratch.
    print(ss.load(state).data_sha256() == template.scan().data_sha256())   # True: the state holds the spec

    # The same script, run twice at once, waits for the lock; a state saved
    # for another template raises rather than being read as a position here.
