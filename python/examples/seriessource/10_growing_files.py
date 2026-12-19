"""Files that grow: plot again from a newer scan.

See python/README.md (files that grow).

A growing recording is plotted again from template.scan(since=...): the
parts that did not change are found in the cache, and the grown last part
is built again, whole.

Run: uv run python examples/seriessource/10_growing_files.py
"""

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import lightspeed
import lightspeed.mpl
import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    cache = folder / "cache"
    for n in (1, 2):
        (folder / f"log-{n}.csv").write_text("value\n" + "".join(f"{i % (n + 7)}\n" for i in range(1000)))

    template = ss.RecordingSpecTemplate(
        files=ss.Glob(folder / "log-*.csv"), id="logs", updates="append",
        tables=[ss.TableTemplate("t", x="time",
                                 columns=[ss.Column("time", "double", unit="s"), ss.Column("value", "double")],
                                 part=ss.Part(arrays={"time": ss.Range(0, "0.01"),
                                                      "value": ss.Csv(ss.FILE, "value")}))])

    def plot(spec):
        built = [(0, 0)]
        fig, ax = plt.subplots()
        lightspeed.mpl.plot_series(ax, spec, cache_folder=cache, progress=lambda done, total: built.append((done, total)))
        return built[-1], [round(float(x), 3) for x in ax.get_xlim()]

    spec = template.scan()
    print(plot(spec))           # ((2000, 2000), [0.0, 19.99]): both files built

    with open(folder / "log-2.csv", "a") as f:
        f.write("".join(f"{i % 9}\n" for i in range(500)))
    spec = template.scan(since=spec)
    print(plot(spec))           # ((1500, 1500), [0.0, 24.99]): only the grown file built again

    plt.close("all")
