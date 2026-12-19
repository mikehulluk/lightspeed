"""Level 3: a logger that starts a new file every hour and deletes old ones.

Built in step 4 (doc/seriessource.md sections 8, 10 and 11.2).

Each file carries its own times (a Unix-time column), so `drop="oldest"`
lets the logger delete its oldest files: positions are kept, and a follower
that fell so far behind that files it never read were deleted is told
(RowsLostError), not left to skip rows silently.

Run: uv run python examples/l3/03_rolling_files.py
"""

import tempfile
from pathlib import Path

import seriessource as ss


def write_hour(folder, hour):
    start = 1_797_584_400 + hour * 3600
    rows = "".join(f"{start + s},{hour}.{s}\n" for s in range(0, 3600, 600))
    (folder / f"run-{hour}.csv").write_text("Unix time (s),Value\n" + rows)


with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    template = ss.RecordingSpecTemplate(
        files=ss.Glob(folder / "run-*.csv"), updates="append", drop="oldest", id="rig",
        tables=[ss.TableTemplate(
            "t", x="time",
            columns=[ss.Column("time", "datetime"), ss.Column("value", "double")],
            part=ss.Part(arrays={"time": ss.Csv(ss.FILE, "Unix time (s)", unit="s", origin="1970-01-01T00:00:00Z"),
                                 "value": ss.Csv(ss.FILE, "Value")}))])

    for hour in range(3):
        write_hour(folder, hour)
    first = template.scan()                              # 3 files, 18 rows: positions 0-17

    write_hour(folder, 3)
    (folder / "run-0.csv").unlink()                      # the logger deletes its oldest file
    later = template.scan(since=first)
    print(later.tables[0].first_position, len(later.tables[0].parts))   # 6 3: run-0's rows keep their positions
    with later.after(first).open() as recording:
        print([p.positions for p in recording.table_of("value").parts()])   # [(18, 24)]: only run-3

    # Fall too far behind: the last file this follower read is deleted. Rows
    # written to it after the follower's last scan may have gone with it.
    write_hour(folder, 4)
    (folder / "run-1.csv").unlink()
    (folder / "run-2.csv").unlink()
    try:
        template.scan(since=first)
    except ss.RowsLostError as error:
        print("raised:", error)       # run-2.csv, the last file read, is gone: rows may have been lost

    # An x range in the template's part with drop="oldest" is refused: each
    # file's range goes on from the rows before it, so a scan after a deletion
    # would move every row. (partsFromFiles, where each file holds its own
    # range, allows it: see examples/l4/06_parts_from_files.py.)
