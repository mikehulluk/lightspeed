"""Level 4: a template over files that each hold their own spec.

Built in step 7 (doc/seriessource.md sections 8 and 12.5).

`parts_from_files=True` takes each matched file's parts from the spec it
holds (an HDF5 file written by `RecordingWriter`, or an .ssrec), so the
template says only the tables, columns and index every file must have
(its index's start says only whether times are moments or elapsed times:
each part keeps its own file's start). A file whose spec says otherwise
raises. Each file keeps its own times,
so `drop="oldest"` works with any index.

Run: uv run --with h5py python examples/l4/06_parts_from_files.py
"""

import json
import tempfile
from pathlib import Path

import seriessource as ss


def trial(folder, n, start):
    with ss.RecordingWriter(folder / f"trial-{n}.h5") as out:
        out.table("t", time=ss.RegularTime(start=start, step="10 ms"), columns=[ss.Column("force", "double")])
        out.write("t", {"force": [float(n)] * 3})


with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    template = ss.RecordingSpecTemplate(
        files=ss.Glob(folder / "trial-*.h5"), parts_from_files=True, updates="append", drop="oldest", id="trials",
        tables=[ss.TableTemplate("t", index=ss.RegularTime(start="2026-12-18T00:00:00Z", step="10 ms"),
                                 columns=[ss.Column("force", "double", unit="N")])])
    template.save(folder / "trials.sstemplate")
    print(json.loads((folder / "trials.sstemplate").read_text())["partsFromFiles"])   # True

    trial(folder, 1, "2026-12-18T09:00:00Z")
    trial(folder, 2, "2026-12-18T09:05:00Z")
    first = template.scan()
    print([(p.start, p.start_row) for p in first.tables[0].parts])
    # [('2026-12-18T09:00:00Z', 0), ('2026-12-18T09:05:00Z', 0)]: each file's own start

    trial(folder, 3, "2026-12-18T09:10:00Z")
    (folder / "trial-1.h5").unlink()                  # the oldest is deleted
    later = template.scan(since=first)
    print(later == ss.load(folder / "trials.sstemplate").scan(since=first))    # True
    print(later.tables[0].first_position, len(later.tables[0].parts))         # 3 2
    with later.after(first).open() as recording:
        print([p.positions for p in recording.table_of("force").parts()])    # [(6, 9)]: only trial 3

    # A file whose spec has other columns is not one of these files.
    with ss.RecordingWriter(folder / "trial-4.h5") as out:
        out.table("t", time=ss.RegularTime(step="10 ms"), columns=[ss.Column("torque", "double")])
        out.write("t", {"torque": [1.0]})
    try:
        template.scan()
    except ss.SpecError as error:
        print("raised:", error)        # trial-4.h5 holds other columns or another index than the template's
