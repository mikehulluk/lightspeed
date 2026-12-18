"""Save a spec as JSON and read it back. Paths are written relative to the
folder the JSON goes in, so the folder can be moved.

Run: uv run python examples/l1/06_json.py
"""

import json
import tempfile
from pathlib import Path

import numpy as np

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    (folder / "data").mkdir()
    np.save(folder / "data" / "y.npy", np.arange(5.0))
    (folder / "data" / "trial.csv").write_text("t,x\n0,1.5\n1,2.5\n")

    specs = {
        "y": ss.Npy(folder / "data" / "y.npy").checked(),
        "x": ss.CsvColumn(folder / "data" / "trial.csv", "x").checked(),
    }
    document = {name: spec.to_json(base=folder) for name, spec in specs.items()}
    (folder / "arrays.json").write_text(json.dumps(document, indent=2))
    print((folder / "arrays.json").read_text())

    # Read back: relative paths are taken from the JSON's folder.
    loaded = json.loads((folder / "arrays.json").read_text())
    for name, obj in loaded.items():
        spec = ss.array_from_json(obj, base=folder)
        assert spec == specs[name]
        print(name, "reads back equal; identity", spec.identity()[:12], "...")
