"""Status codes: what each row is, drawn as the recording says.

See doc/seriessource.md, section 7.6, and python/README.md (status).

The recording lists its status codes once. "absent" rows are breaks in the
line, marked with each code's label, marker and colour; "skip" rows are
joined over. A code the recording does not declare raises when it is read.

Run: uv run python examples/seriessource/04_status.py
"""

import tempfile
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import lightspeed
import lightspeed.mpl
import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    cache = folder / "cache"
    status = np.zeros(10_000, dtype=np.uint8)
    status[2_000:2_010] = 9
    status[7_000] = 5
    with h5py.File(folder / "run.h5", "w") as f:
        f["force"] = np.sin(np.arange(10_000) / 300)
        f["force_status"] = status

    codes = [ss.StatusCode(0, "valid", label="ok"),
             ss.StatusCode(5, "absent", label="saturated", marker="triangle", color="orange"),
             ss.StatusCode(9, "absent", label="dropped", marker="cross", color="red")]
    spec = ss.from_hdf5(folder / "run.h5", "/force", step="1 ms", status={"force": "/force_status"}, codes=codes)

    fig, ax = plt.subplots()
    plot = lightspeed.mpl.plot_series(ax, spec, label="force", cache_folder=cache)
    print([text.get_text() for text in ax.legend().get_texts()])   # ['force', 'saturated', 'dropped']

    # Zoomed in, the line breaks at each dropped row, and a red cross marks it.
    ax.set_xlim(1.99, 2.02)
    print(np.isnan(plot.lines[0].get_ydata()).sum())               # 10

    # Labels, markers and colours are not in the pyramid: drawing them
    # another way builds nothing. A caller's missing_styles, by code, wins.
    built = []
    fig, ax = plt.subplots()
    lightspeed.mpl.plot_series(ax, spec, cache_folder=cache, progress=lambda done, total: built.append(done),
                           missing_styles={9: lightspeed.MissingStyle(label="dropout", marker="circle", color="blue")})
    print([text.get_text() for text in ax.legend().get_texts()], built)   # ['saturated', 'dropout'] []

    # The order the codes are listed in gives each its mask bit, so it is.
    reordered = ss.from_hdf5(folder / "run.h5", "/force", step="1 ms", status={"force": "/force_status"},
                             codes=[codes[0], codes[2], codes[1]])
    print(lightspeed.pyramid_keys(reordered) != lightspeed.pyramid_keys(spec))   # True

    # A code not declared raises when it is read: here, when the pyramid is built.
    status[500] = 3
    with h5py.File(folder / "other.h5", "w") as f:
        f["force"] = np.sin(np.arange(10_000) / 300)
        f["force_status"] = status
    other = ss.from_hdf5(folder / "other.h5", "/force", step="1 ms", status={"force": "/force_status"}, codes=codes)
    try:
        lightspeed.mpl.plot_series(plt.subplots()[1], other, cache_folder=cache)
    except ss.SourceChangedError as error:
        print("raised:", error)            # ... row 500: status code 3 is not declared in statusCodes

    plt.close("all")
