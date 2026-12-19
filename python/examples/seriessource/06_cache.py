"""The cache: pyramids named by what the data is, never by where it is.

See doc/seriessource.md, section 13.2 (cache key) and doc/cache-format.md.

Each (part, column) has a pyramid, <key>.h5, where the key is a hash of the
arrays' identities, worked out without opening a file. A checked file
(spec.checked()) is named by its block checks, so moving or copying it
keeps its pyramid. An unchecked file is named by its path, size and times,
so touching it builds the pyramid again. The cache folder is capped
(lightspeed.cache_limit(), 10 GB by default): the pyramids opened least
recently are removed when a build finishes.

Run: uv run python examples/seriessource/06_cache.py
"""

import shutil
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
    with h5py.File(folder / "run.h5", "w") as f:
        f["force"] = np.random.default_rng(1).normal(size=300_000)

    def builds(spec):
        """How many rows plotting `spec` builds pyramids for."""
        built = [0]
        fig, ax = plt.subplots()
        with lightspeed.mpl.plot_series(ax, spec, cache_folder=cache, progress=lambda done, total: built.append(done)):
            pass
        plt.close(fig)
        return built[-1]

    checked = ss.from_hdf5(folder / "run.h5", "/force", step="1 ms").checked()
    keys = lightspeed.pyramid_keys(checked)          # no file is opened for these
    print(len(keys[0]))                              # 32 hex digits
    print(builds(checked))                           # 300000: built
    print(sorted(p.name for p in cache.glob("*.h5")) == [f"{keys[0]}.h5"])   # True
    print(builds(checked))                           # 0: found

    # Moved: the same data, so the same key.
    (folder / "moved").mkdir()
    shutil.move(folder / "run.h5", folder / "moved" / "run.h5")
    moved = ss.from_hdf5(folder / "moved" / "run.h5", "/force", step="1 ms").checked()
    print(lightspeed.pyramid_keys(moved) == keys, builds(moved))   # True 0

    # Unchecked, touched: built again, from the file as it is now.
    unchecked = ss.from_hdf5(folder / "moved" / "run.h5", "/force", step="1 ms")
    print(builds(unchecked))                         # 300000
    (folder / "moved" / "run.h5").touch()
    print(builds(unchecked))                         # 300000

    # The cap: with room for one pyramid, building another removes the others.
    print(lightspeed.cache_limit())                  # 10000000000
    print(len(list(cache.glob("*.h5"))))             # 3
    lightspeed.cache_limit(1)
    np.save(folder / "other.npy", np.zeros(1000))
    print(builds(ss.from_npy(folder / "other.npy")))  # 1000
    print(len(list(cache.glob("*.h5"))))             # 1: only the one just built stays
    lightspeed.cache_limit(10_000_000_000)
    lightspeed.cache_limit(10_000_000_000)

    plt.close("all")
