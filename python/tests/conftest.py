"""Shared helpers: series made from seriessource specs, in a cache of the test's own."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pytest
import seriessource as ss

matplotlib.use("Agg")

import lightspeed  # noqa: E402


@pytest.fixture(autouse=True)
def own_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every test caches in a folder of its own, with the default cap."""
    cache = tmp_path / "default-cache"
    monkeypatch.setenv("LIGHTSPEED_CACHE_FOLDER", str(cache))
    limit = lightspeed.cache_limit()
    yield cache
    lightspeed.cache_limit(limit)


def npy_spec(folder: Path, values: np.ndarray, *, name: str = "y", step: str | None = None,
             status: np.ndarray | None = None, codes=None) -> ss.RecordingSpec:
    """A one-column spec of `values` in a .npy file (and their status codes)."""
    np.save(folder / f"{name}.npy", np.asarray(values))
    arrays = {name: ss.Npy(folder / f"{name}.npy")}
    columns = [ss.Column(name, {"f": "double", "i": "integer", "u": "natural", "b": "boolean"}[
        np.asarray(values).dtype.kind])]
    if step is not None:  # an x range of elapsed time: "1 ms" is 0, 1, 2... ms
        number, unit = step.split(" ")
        arrays["time"] = ss.Range(0, number)
        columns.insert(0, ss.Column("time", "double", unit=unit))
    part = ss.Part(arrays=arrays,
                   status={name: ss.Npy(folder / f"{name}-status.npy")} if status is not None else None)
    if status is not None:
        np.save(folder / f"{name}-status.npy", np.asarray(status))
    return ss.RecordingSpec(id=name, tables=[ss.Table("t", columns=columns, parts=[part], x="time" if step else None)],
                            status_codes=codes if status is not None else None)


def irregular_spec(folder: Path, x: np.ndarray, y: np.ndarray) -> ss.RecordingSpec:
    """A spec of `y` placed by `x`, a stored x column of numbers."""
    np.save(folder / "x.npy", np.asarray(x))
    np.save(folder / "y.npy", np.asarray(y))
    return ss.RecordingSpec(id="xy", tables=[ss.Table(
        "t", columns=[ss.Column("x", "double"), ss.Column("y", "double")],
        parts=[ss.Part(arrays={"x": ss.Npy(folder / "x.npy"), "y": ss.Npy(folder / "y.npy")})], x="x")])


@pytest.fixture
def chunk_size(monkeypatch: pytest.MonkeyPatch):
    """Sets the rows per level-0 bucket, for this test: chunk_size(8)."""
    return lambda rows: monkeypatch.setattr("lightspeed.constants._CHUNK_SIZE", rows)


@pytest.fixture
def view_of(tmp_path: Path, chunk_size):
    """Opens a RecordingView over a spec, closed after the test; `chunk_size=`
    sets the rows per level-0 bucket first."""
    views = []

    def make(spec: ss.RecordingSpec, column: str | None = None, **options) -> lightspeed.RecordingView:
        options.setdefault("cache_folder", tmp_path / "cache")
        if "chunk_size" in options:
            chunk_size(options.pop("chunk_size"))
        view = lightspeed.RecordingView(spec, column, **options)
        views.append(view)
        return view

    yield make
    for view in views:
        view.close()
