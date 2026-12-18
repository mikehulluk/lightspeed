"""Level 3: saving a template, and its identity.

PLANNED INTERFACE (step 4, doc/seriessource.md sections 8 and 11.1): not built yet.

A template saves as JSON like a spec ("kind": "template"), with its glob
relative to its folder. `template.identity()` (templateSha256) is what a
follower's state records: changing a title or a unit keeps it, so the state
stays valid; changing what files are read or how does not.

Run: uv run python examples/l3/07_save_and_identity.py
"""

import tempfile
from pathlib import Path

import seriessource as ss


def template(unit, step="1 s"):
    return ss.RecordingSpecTemplate(
        files=ss.Glob("logs/run-*.csv"), updates="append", id="rig", title="Rig",
        tables=[ss.TableTemplate("t", index=ss.RegularTime(step=step), columns=[ss.Column("v", "double", unit=unit)],
                                 part=ss.Part(arrays={"v": ss.CsvColumn(ss.FILE, "v")}))])


with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    t = template("N")
    t.save(folder / "rig.template.json")
    print((folder / "rig.template.json").read_text()[:300])
    loaded = ss.load(folder / "rig.template.json")       # a template or a spec: whichever the file holds
    print(type(loaded).__name__)                         # RecordingSpecTemplate

    print(template("N").identity() == template("kN").identity())               # True: units are labels
    print(template("N").identity() == template("N", step="2 s").identity())    # False: times change
