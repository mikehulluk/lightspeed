"""Refused, never guessed: anything the format does not define, and
anything that might be wrong, is an error naming its place.

Run: uv run python examples/04_refusals.py
"""

import json
import tempfile
import zipfile
from pathlib import Path

import figo

HERE = Path(__file__).parent
document = json.loads((HERE / "02-phase-plot.spec.json").read_bytes())


def refused(change):
    changed = json.loads(json.dumps(document))
    change(changed)
    try:
        figo.loads(json.dumps(changed))
    except figo.FormatError as error:
        print("refused:", error)
    else:
        raise AssertionError("not refused")


artists = lambda d: d["figure"]["panels"][0]["artists"]  # noqa: E731

refused(lambda d: artists(d)[0].update(colour="red"))
# -> figure.panels[0].artists[0].colour: is not a field of a 'line'
refused(lambda d: artists(d)[0].update(label=None))
# -> figure.panels[0].artists[0].label: null is never a value: leave the field out
refused(lambda d: artists(d)[0].update(kind="area"))
# -> figure.panels[0].artists[0].kind: 'area' is not one of 'line', 'scatter', 'stem', 'timeSeries', 'image'
refused(lambda d: artists(d)[0].update(lineStyle="dotted"))
# -> figure.panels[0].artists[0].lineStyle: 'dotted' is not one of '-', '--', '-.', ':', 'none'
refused(lambda d: artists(d)[0].update(color="C0"))
# -> figure.panels[0].artists[0].color: 'C0' must be a colour: #rrggbb, #rrggbbaa or a CSS colour name
refused(lambda d: artists(d)[1].update(data="elsewhere"))
# -> figure.panels[0].artists[1].data: 'elsewhere' is not one of the package's datasets
refused(lambda d: d["figure"]["panels"][0]["x"].update(kind="time"))
# -> figure.panels[0].decorations[0]: an arrow is only on a panel whose x and y axes are both continuous
refused(lambda d: d.update(figo=2))
# -> figo: format version 2, made by another version of figo; ... rebuild the package

# A key given twice, NaN: not JSON this format reads.
for text in ('{"figo": 3, "figo": 3}', '{"figo": NaN}'):
    try:
        figo.loads(text)
    except figo.FormatError as error:
        print("refused:", error)

# A package with an entry it does not list.
PREVIEW = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108000000003a7e9b55"
                        "0000000a49444154789c63f80f0001010100b138f6140000000049454e44ae426082")
table_only = figo.FigurePackage(
    figure=figo.Figure(id="nothing", title="Nothing", panels=[figo.Panel(
        id="p", x=figo.ContinuousAxis(), y=figo.ContinuousAxis())]),
    views=[figo.View(id="nothing")])
with tempfile.TemporaryDirectory() as folder:
    path = figo.write(Path(folder) / "nothing.figo", table_only, [], preview_png=PREVIEW)
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("notes.txt", "hello")
    try:
        figo.open(path)
    except figo.PackageError as error:
        print("refused:", error)    # 'notes.txt' is not an entry of a figure package
