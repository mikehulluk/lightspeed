"""Level 3: what a template promises about its files, and what happens when
the files break the promise.

PLANNED INTERFACE (step 4, doc/seriessource.md sections 9 and 11.2): not built yet.

updates="none" (the default): files do not change. "append": new files after
the last, and the last file growing at its end. "replace": anything, and a
change gives a fresh spec. A broken promise raises, naming the file.

Run: uv run python examples/l3/05_broken_promises.py
"""

import tempfile
from pathlib import Path

import seriessource as ss


def template(folder, updates):
    return ss.RecordingSpecTemplate(
        files=ss.Glob(folder / "run-*.csv"), updates=updates, id="rig",
        tables=[ss.TableTemplate("t", index=ss.RegularTime(step="1 s"), columns=[ss.Column("v", "double")],
                                 part=ss.Part(arrays={"v": ss.CsvColumn(ss.FILE, "v")}))])


with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    (folder / "run-1.csv").write_text("v\n1\n2\n")
    (folder / "run-2.csv").write_text("v\n3\n")

    # "none": a file that grew raises.
    fixed = template(folder, "none")
    before = fixed.scan()
    with open(folder / "run-2.csv", "a") as out:
        out.write("4\n")
    try:
        fixed.scan(since=before)
    except ss.SourceChangedError as error:
        print("none:", error)              # run-2.csv grew, but the template says its files do not change

    # "append": growth is fine; an edit to rows already read is not.
    growing = template(folder, "append")
    before = growing.scan()
    (folder / "run-1.csv").write_text("v\n1\n9\n")       # an earlier file rewritten
    try:
        growing.scan(since=before)
    except ss.SourceRewrittenError as error:
        print("append:", error)            # run-1.csv was rewritten: only the last file may grow
    (folder / "run-0.csv").write_text("v\n0\n")           # a new file that sorts before those read
    try:
        growing.scan(since=before)
    except ss.SourceRewrittenError as error:
        print("append:", error)

    # To start again, follow from scratch (and rebuild the output).
    state = folder / "out.state.json"
    with growing.follow(state=state, from_scratch=True) as new:
        print(new.from_scratch, new.reason)               # True asked
