"""Level 3: saving a template, and its identity.

Built in step 4 (doc/seriessource.md sections 8 and 11.1).

A template saves as JSON like a spec ("kind": "template"), with its glob
relative to its folder. `template.template_sha256()` (templateSha256) is what a
follower's state records: changing a title or a unit keeps it, so the state
stays valid; changing what files are read or how does not.

Run: uv run python examples/l3/07_save_and_identity.py
"""

import tempfile
from pathlib import Path

import seriessource as ss


def template(unit, step=1):
    return ss.RecordingSpecTemplate(
        files=ss.Glob("logs/run-*.csv"), updates="append", id="rig", title="Rig",
        tables=[ss.TableTemplate("t", x="time",
                                 columns=[ss.Column("time", "double", unit="s"), ss.Column("v", "double", unit=unit)],
                                 part=ss.Part(arrays={"time": ss.Range(0, step), "v": ss.Csv(ss.FILE, "v")}))])


with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    t = template("N")
    t.save(folder / "rig.sstemplate")
    print((folder / "rig.sstemplate").read_text()[:300])
    loaded = ss.load_template(folder / "rig.sstemplate")   # ss.load gives a spec; a template is loaded so
    print(type(loaded).__name__)                         # RecordingSpecTemplate

    print(template("N").template_sha256() == template("kN").template_sha256())               # True: units are labels
    print(template("N").template_sha256() == template("N", step=2).template_sha256())    # False: times change
