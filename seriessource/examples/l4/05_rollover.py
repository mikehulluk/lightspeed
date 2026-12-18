"""Level 4: a writer that starts a new file every so often, and the template
that reads them all.

Built in step 7 (doc/seriessource.md section 12.5).

With `rollover`, each file is finished, holding its own spec, and renamed
into place when the next begins. `out.template` reads every file the
writer makes (a glob of their names, with `partsFromFiles`), and is
followed like any other template. A writer started again continues the
numbering, and begins a new run with a new start.

Run: uv run --with h5py python examples/l4/05_rollover.py
"""

import tempfile
from pathlib import Path

import numpy as np

import seriessource as ss


def log(folder, start, hours):
    """A logger: one reading a minute, a file each hour of data time."""
    with ss.RecordingWriter(folder, rollover=ss.Every("1 h"), name="rig-{n:04d}", id="rig") as out:
        out.table("t", time=ss.RegularTime(start=start, step="1 min"), columns=[ss.Column("v", "double")])
        for minute in range(0, hours * 60, 25):        # rows arrive in batches of 25 minutes
            out.write("t", {"v": np.arange(minute, minute + 25, dtype=float)})
    return out


with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder) / "rig"
    out = log(folder, "2026-12-18T09:00:00Z", 2)
    print(sorted(p.name for p in folder.iterdir()))   # ['rig-0000.h5', 'rig-0001.h5', 'rig-0002.h5']: 09h, 10h, 11h
    print([p.row_count for p in out.spec.tables[0].parts])   # [60, 60, 5]: cut at each hour of data time

    template = out.template                       # files rig-*.h5, partsFromFiles, updates="append"
    template.save(folder.parent / "rig.sstemplate")
    first = template.scan()
    print(first == out.spec)                      # True: the files hold what was written

    with template.follow(state=folder.parent / "means.ssfollow") as new:
        with new.spec.open() as recording:
            print(new.reason, [p.positions for p in recording.table_of("v").parts()])
            # first [(0, 60), (60, 120), (120, 125)]

    # Started again later: a new run with its own start, numbered on.
    log(folder, "2026-12-18T14:00:00Z", 1)
    print(sorted(p.name for p in folder.iterdir())[3:])   # ['rig-0003.h5', 'rig-0004.h5']
    with template.follow(state=folder.parent / "means.ssfollow") as new:
        with new.spec.open() as recording:
            parts = list(recording.table_of("v").parts())
        print(new.reason, [p.positions for p in parts])        # None [(125, 185), (185, 200)]
        print(parts[0].joins_previous, parts[1].joins_previous)   # False True: a gap between the runs only
