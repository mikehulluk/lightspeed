"""Level 3: a folder of files made into one recording by a template.

Built in step 4 (doc/seriessource.md sections 8 and 9).

A RecordingSpecTemplate is a RecordingSpec whose parts are made by a rule:
a glob of files, and one part written with placeholders (ss.FILE is the
matched file). `scan()` finds the files and gives an ordinary, checked
RecordingSpec, one part per file.

Run: uv run python examples/l3/01_folder_of_trials.py
"""

import tempfile
from pathlib import Path

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    for n in (1, 2, 9, 10):  # trial-9 sorts before trial-10: numbers compare as numbers
        rows = "".join(f"{n * 100 + i},{i * 0.5}\n" for i in range(5))
        (folder / f"trial-{n}.csv").write_text("Force (N),Position (mm)\n" + rows)

    template = ss.RecordingSpecTemplate(
        files=ss.Glob(folder / "trial-*.csv"),
        id="trials",
        tables=[ss.TableTemplate(
            "t",
            x="time",
            columns=[ss.Column("time", "double", unit="ms"),
                     ss.Column("force", "double", unit="N"), ss.Column("x", "double", unit="mm")],
            # One trial after another, 10 ms apart: each file's range goes on
            # from the file before's.
            part=ss.Part(arrays={"time": ss.Range(0, 10),
                                 "force": ss.Csv(ss.FILE, "Force (N)"),
                                 "x": ss.Csv(ss.FILE, "Position (mm)")}))])

    spec = template.scan()                  # reads each file once; writes nothing
    for part in spec.tables[0].parts:
        print(Path(part.arrays["force"].file.path).name, part.arrays["time"].start_row, part.row_count)
    # trial-1.csv 0 5
    # trial-2.csv 5 5
    # trial-9.csv 10 5
    # trial-10.csv 15 5

    # The scanned spec is an ordinary level-2 spec: checked, saved, read.
    with spec.open() as recording:
        for part in recording.table_of("force").parts():
            print(part.positions, part.arrays["force"].read_range(0, 1))
