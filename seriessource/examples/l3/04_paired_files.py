"""Level 3: placeholders pair each data file with a file beside it.

Built in step 4 (doc/seriessource.md section 8).

`ss.FILE` is the matched file; `ss.FilePattern("{dir}/{stem}.status.csv")`
is a file named after it ({dir} its folder, {stem} its name without the
extension). Here each run has its status codes in a file of its own.

Run: uv run --with h5py python examples/l3/04_paired_files.py
"""

import tempfile
from pathlib import Path

import h5py
import numpy as np

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    for n in range(3):
        with h5py.File(folder / f"run-{n}.h5", "w") as f:
            f["force"] = np.arange(4.0) + 10 * n
        (folder / f"run-{n}.status.csv").write_text("ok\n0\n0\n1\n0\n")

    template = ss.RecordingSpecTemplate(
        files=ss.Glob(folder / "run-*.h5"), id="rig", status_codes=ss.VALID_INVALID,
        tables=[ss.TableTemplate(
            "t", x="time",
            columns=[ss.Column("time", "double", unit="ms"), ss.Column("force", "double", unit="N")],
            part=ss.Part(arrays={"time": ss.Range(0, 1), "force": ss.Hdf5(ss.FILE, "/force")},
                         status={"force": ss.Csv(ss.FilePattern("{dir}/{stem}.status.csv"), "ok")}))])

    spec = template.scan()
    part = spec.tables[0].parts[1]
    print(Path(part.arrays["force"].file.path).name, Path(part.status["force"].file.path).name)
    # run-1.h5 run-1.status.csv
    with spec.open() as recording:
        print([p.status["force"].read_range(0, 4).tolist() for p in recording.table_of("force").parts()])
    # A data file without its status file raises when scanned, naming both.
