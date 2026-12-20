# seriessource

Describe recorded array data where it lies, with no intermediate write: one
specification, in Python and JSON, read by lightspeed, timeseries.basis,
limelight and figo. The reference is
[../doc/seriessource.md](../doc/seriessource.md); why its rules are as they
are, [../doc/seriessource-decisions.md](../doc/seriessource-decisions.md).

```python
import numpy as np
import seriessource as ss

np.save("force.npy", np.linspace(0.0, 1.0, 10_000))
spec = ss.from_npy("force.npy", step="1 ms").checked()    # x: a "time" column in s, 1 ms apart
spec.save("force.ssrec")                                   # the spec, beside its file

spec = ss.load("force.ssrec")
with spec.open() as recording:
    force = recording.column("force")
    print(force.length, force.read(0, 3))                  # 10000 [0.  0.0001  0.0002]
    print(recording.column("time").read(0, 3))             # [0.  0.001  0.002]
```

- **Level 1**, one array of one file: `ss.Hdf5`, `ss.Npy`, `ss.Raw`,
  `ss.Csv`, and 2-D `ss.Array2D` (an HDF5 dataset, an `.npy`, a raw file,
  or a PNG, TIFF or JPEG image with the extra `seriessource[images]`).
- **Level 2**, a recording: `ss.RecordingSpec` of tables of named, typed
  columns in parts, each table along an optional x column, and `images`;
  made by hand or with `ss.from_hdf5`, `from_npy`, `from_raw`, `from_csv`.
- **Level 3**, a template over a folder of files that come and go:
  `ss.RecordingSpecTemplate`, scanned and followed.
- **Writing**: `ss.RecordingWriter` writes arrays from memory and gives the
  checked spec that reads them back exactly.
- **Downloads** of `https` files, all through `ss.downloads` (sign-in with
  the extra `seriessource[signin]`).
- **JSON**: `ss.read_json` and `ss.write_json`, the one reader and writer
  of every document, figo's included.

Examples, one folder per level, are in [examples/](examples/README.md).
