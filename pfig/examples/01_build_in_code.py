"""A figure package's document built in code, written as spec.json bytes and read back.

The model is plain frozen dataclasses, one per object of the format, every
field given by keyword, named as the format names it in snake_case
(`colorBy` is `color_by`). A field left out is not written: its default is
the format's. This is example 02-phase-plot.spec.json, built.

Run: uv run python examples/01_build_in_code.py
"""

import json
from pathlib import Path

import pfig

HERE = Path(__file__).parent

data = "population-simulation"
package = pfig.FigurePackage(
    datasets=[pfig.HeldDataset(id=data, data_sha256="0b9a8c7d6e5f4a3b2c1d0e9f8a7b6c5d4e3f2a1b0c9d8e7f6a5b4c3d2e1f0a9b")],
    figure=pfig.Figure(
        id="phase-plot",
        title="Predators against prey",
        size=pfig.Size(width=pfig.Percent(value=60), aspect=1.0),
        panels=[pfig.Panel(
            id="plot",
            x=pfig.ContinuousAxis(label="Prey"),
            y=pfig.ContinuousAxis(label="Predators"),
            artists=[
                # Any column may be x: neither prey nor predator is the table's x column.
                pfig.Line(data=data, x="prey", y="predator", color="#1f77b4", label="Trajectory"),
                pfig.Scatter(data=data, x="prey", y="predator", color_by="season", color_label="Season",
                             marker="o", size=12, label="Each season"),
            ],
            decorations=[pfig.Arrow(start=(40.0, 9.0), end=(40.0, 9.0), label="Fixed point", label_offset=(8, -14))],
        )],
    ),
    views=[pfig.View(id="phase-plot")],
)

spec_json = pfig.dumps(package)                    # every rule checked, then canonical bytes
print(spec_json.decode()[:60].replace("\n", " "))  # -> {   "datasets": [     {       "dataSha256": ...
assert pfig.loads(spec_json) == package            # read back: the same model
assert pfig.dumps(pfig.loads(spec_json)) == spec_json   # and the same bytes
assert json.loads(spec_json) == json.loads((HERE / "02-phase-plot.spec.json").read_bytes())
print("same as 02-phase-plot.spec.json")

# The examples' documents, each read and written back as the same JSON.
for path in sorted(HERE.glob("*.spec.json")):
    document = pfig.loads(path.read_bytes())
    assert json.loads(pfig.dumps(document)) == json.loads(path.read_bytes())
    print(path.name, "->", document.figure.id, [type(a).__name__ for p in document.figure.panels for a in p.artists])
# -> 05-image.spec.json -> camera-frame ['Image']
