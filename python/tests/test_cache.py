"""Pyramid files in the cache folder: schema 5, named by key, capped."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import h5py
import numpy as np
import pytest
import seriessource as ss
from conftest import irregular_spec, npy_spec

import lightspeed
from lightspeed.cache import get_or_build, open_pyramid
from lightspeed.constants import SCHEMA_VERSION
from lightspeed.pyramid import _OnDisk


def test_level_zero_holds_each_chunks_extremes(tmp_path: Path, view_of) -> None:
    values = np.arange(37, dtype=np.float64)
    pyramid = view_of(npy_spec(tmp_path, values), chunk_size=4).pieces[0].pyramid
    assert pyramid.source_length == 37 and pyramid.chunk_size == 4 and pyramid.irregular_x is False
    y_min, y_max = pyramid.read(0, "y_min"), pyramid.read(0, "y_max")
    assert y_min.shape[0] == math.ceil(37 / 4)
    for bucket in range(len(y_min)):
        chunk = values[bucket * 4:(bucket + 1) * 4]
        assert (y_min[bucket], y_max[bucket]) == (chunk.min(), chunk.max())


def test_an_irregular_pyramid_keeps_x_extremes(tmp_path: Path, view_of) -> None:
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.uniform(0.5, 2.0, size=25))
    pyramid = view_of(irregular_spec(tmp_path, x, rng.normal(size=25)), "y", chunk_size=4).pieces[0].pyramid
    assert pyramid.irregular_x is True
    np.testing.assert_array_equal(pyramid.read(0, "x_min", 0, 2), [x[0], x[4]])
    for level in range(pyramid.n_levels):
        assert len(pyramid.read(level, "x_min")) == len(pyramid.read(level, "y_min"))


def test_the_file_is_named_by_its_key_and_has_no_memo(tmp_path: Path, view_of) -> None:
    spec = npy_spec(tmp_path, np.arange(100.0))
    view = view_of(spec, chunk_size=8)
    [key] = lightspeed.pyramid_keys(spec)
    pyramid = view.pieces[0].pyramid
    assert pyramid.path == tmp_path / "cache" / f"{key}.h5" and len(key) == 32
    assert sorted(p.name for p in (tmp_path / "cache").iterdir() if p.is_file()) == [f"{key}.h5"]
    with h5py.File(pyramid.path, "r") as file:
        assert file.attrs["schema_version"] == SCHEMA_VERSION == 7 and file.attrs["key"] == key
        assert file.attrs["source_path_hint"].endswith("y.npy")


def test_a_corrupt_or_old_file_is_built_again(tmp_path: Path, view_of) -> None:
    spec = npy_spec(tmp_path, np.arange(100.0))
    view_of(spec, chunk_size=8).close()
    [key] = lightspeed.pyramid_keys(spec)
    path = tmp_path / "cache" / f"{key}.h5"
    with h5py.File(path, "a") as file:
        del file["/buckets"]
    assert open_pyramid(tmp_path / "cache", key) is None
    assert len(view_of(spec, chunk_size=8).pieces[0].pyramid.read(0, "y_max")) == 13
    with h5py.File(path, "a") as file:  # a level's buckets cut short
        buckets = file["/buckets"][:-1]
        del file["/buckets"]
        file["/buckets"] = buckets
    assert open_pyramid(tmp_path / "cache", key) is None
    with h5py.File(path, "a") as file:
        file.attrs["schema_version"] = 6
    assert open_pyramid(tmp_path / "cache", key) is None
    view_of(spec, chunk_size=8)
    with h5py.File(path, "r") as file:
        assert file.attrs["schema_version"] == 7
    path.write_bytes(b"not an HDF5 file at all")
    assert open_pyramid(tmp_path / "cache", key) is None
    path.write_bytes(b"")
    assert open_pyramid(tmp_path / "cache", key) is None


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs file permissions that bind")
def test_a_file_that_cannot_be_read_raises_rather_than_building_again(tmp_path: Path, view_of) -> None:
    spec = npy_spec(tmp_path, np.arange(100.0))
    view_of(spec, chunk_size=8).close()
    [key] = lightspeed.pyramid_keys(spec)
    path = tmp_path / "cache" / f"{key}.h5"
    path.chmod(0)
    try:
        with pytest.raises(PermissionError):
            open_pyramid(tmp_path / "cache", key)
        with pytest.raises(PermissionError):
            view_of(spec, chunk_size=8)
    finally:
        path.chmod(0o644)


def test_progress_counts_the_rows_built_and_a_hit_reports_nothing(tmp_path: Path, view_of, monkeypatch) -> None:
    monkeypatch.setattr("lightspeed.pyramid.STREAM_BLOCK", 1024)
    spec = npy_spec(tmp_path, np.arange(5000.0))
    reports: list[tuple[int, int]] = []
    view_of(spec, chunk_size=8, progress=lambda d, t: reports.append((d, t)))
    assert reports == [(1024, 5000), (2048, 5000), (3072, 5000), (4096, 5000), (5000, 5000)]
    reports.clear()
    view_of(spec, chunk_size=8, progress=lambda d, t: reports.append((d, t)))
    assert reports == []


def test_x_that_goes_back_is_refused_at_build(tmp_path: Path, view_of, monkeypatch) -> None:
    x = np.arange(40, dtype=np.float64)
    x[25] = 3.0
    # seriessource refuses an x column that decreases, as it is read.
    with pytest.raises(ss.SourceChangedError, match="the x at row 25 is before"):
        view_of(irregular_spec(tmp_path, x, np.arange(40.0)), "y", chunk_size=4)
    # Nothing half-built is left for a later call to pick up.
    assert not list((tmp_path / "cache").glob("*.h5"))

    monkeypatch.setattr("lightspeed.pyramid.STREAM_BLOCK", 32)
    x = np.arange(64, dtype=np.float64)
    x[32] = 30.5  # the first row of the second block steps back
    with pytest.raises(ss.SourceChangedError, match="the x at row 32 is before"):
        view_of(irregular_spec(tmp_path, x, np.arange(64.0)), "y", chunk_size=4)


def test_the_cache_limit(tmp_path: Path, view_of) -> None:
    assert lightspeed.cache_limit() == 10_000_000_000
    with pytest.raises(ValueError):
        lightspeed.cache_limit(-1)
    with pytest.raises(ValueError, match="is not a size"):
        lightspeed.cache_limit("lots")
    assert lightspeed.cache_limit("100 GB") == 100_000_000_000
    assert lightspeed.cache_limit("512 MiB") == 512 * 2**20
    lightspeed.cache_limit(10_000_000_000)
    paths, specs = [], []
    for k in range(4):
        folder = tmp_path / f"s{k}"
        folder.mkdir()
        specs.append(npy_spec(folder, np.random.default_rng(k).normal(size=20_000)))
        view = view_of(specs[-1], chunk_size=8)
        paths.append(view.pieces[0].pyramid.path)
        view.close()
        os.utime(paths[-1], ns=(k * 10**9, k * 10**9))  # opened in this order
    sizes = [p.stat().st_size for p in paths]
    # Room for two: building a fifth removes the three opened longest ago.
    lightspeed.cache_limit(sum(sizes[2:]) + max(sizes) + 100)
    folder = tmp_path / "s4"
    folder.mkdir()
    newest = view_of(npy_spec(folder, np.random.default_rng(9).normal(size=20_000)), chunk_size=8).pieces[0].pyramid.path
    assert [p.exists() for p in paths] == [False, False, True, True] and newest.exists()
    # Opening a pyramid counts as using it.
    view_of(specs[2], chunk_size=8)
    assert paths[2].stat().st_mtime > paths[3].stat().st_mtime


def _parts(folder: Path, count: int, rows: int) -> ss.RecordingSpec:
    for k in range(count):
        np.save(folder / f"{k}.npy", np.arange(float(rows)) + k)
    return ss.RecordingSpec(id="r", tables=[ss.Table("t", columns=[ss.Column("time", "double", unit="s"),
                                                           ss.Column("y", "double")], parts=[
        ss.Part(arrays={"time": ss.Range(k * rows, 1), "y": ss.Npy(folder / f"{k}.npy")}) for k in range(count)],
        x="time")])


def test_what_a_view_opens_is_kept_even_over_the_limit(tmp_path: Path, view_of) -> None:
    lightspeed.cache_limit(0)
    view = view_of(_parts(tmp_path, 3, 1000), chunk_size=8)
    assert all(piece.pyramid.path.exists() for piece in view.pieces)


def test_the_folder_is_trimmed_once_per_view_opened(tmp_path: Path, view_of, monkeypatch) -> None:
    trims = []
    monkeypatch.setattr("lightspeed.recording.keep_within_limit", lambda folder, keep: trims.append(len(keep)))
    spec = _parts(tmp_path, 30, 100)
    view_of(spec, chunk_size=8)
    assert trims == [30]
    view_of(spec, chunk_size=8)  # every pyramid there: nothing built, nothing trimmed
    assert trims == [30]


def test_get_or_build_checks_the_rows(tmp_path: Path) -> None:
    def read(start, stop):
        return np.arange(5.0), None, np.zeros(5, np.uint32)
    with pytest.raises(lightspeed.InvalidSeriesError, match="rows 0 to 6 gave 5 values"):
        get_or_build(tmp_path, "k" * 32, read, length=6, chunk_size=4, dtype=np.dtype("f8"), x_dtype=None)
    pyramid = get_or_build(tmp_path, "k" * 32, read, length=5, chunk_size=4, dtype=np.dtype("f8"), x_dtype=None)
    assert pyramid.read(0, "y_max").tolist() == [3.0, 4.0]
    assert (tmp_path / f"{'k' * 32}.h5").exists()


def test_a_large_level_is_read_from_its_file(tmp_path: Path, view_of, monkeypatch) -> None:
    monkeypatch.setattr("lightspeed.pyramid._IN_MEMORY_BUCKETS", 10)
    monkeypatch.setattr("lightspeed.pyramid._MAX_OPEN_FILES", 2)
    values = np.random.default_rng(0).normal(size=4000)
    x = np.cumsum(np.random.default_rng(1).uniform(0.5, 1.5, 4000))
    for _ in ("built", "opened"):
        view = view_of(irregular_spec(tmp_path, x, values), "y", chunk_size=8)
        pyramid = view.pieces[0].pyramid
        assert isinstance(pyramid._levels[0]["y_min"], _OnDisk)
        assert not isinstance(pyramid._levels[-1]["y_min"], _OnDisk)
        assert not isinstance(pyramid._levels[0]["x_min"], _OnDisk)  # searched on every zoom
        frame = view.frame(x[100], x[3000], width_px=200)
        assert frame.result.level == 0
        low, high = values[100:3001].min(), values[100:3001].max()
        assert np.nanmin(frame.y_min) == low and np.nanmax(frame.y_max) == high
        view.close()
    from lightspeed.pyramid import _open_files
    assert pyramid.path not in _open_files


_MANY_PARTS = """
import resource, sys, numpy as np, seriessource as ss, lightspeed, lightspeed.pyramid
from pathlib import Path
folder, parts = Path(sys.argv[1]), int(sys.argv[2])
if sys.argv[3] == "on disk":
    lightspeed.pyramid._IN_MEMORY_BUCKETS = 0
for k in range(parts):
    np.save(folder / f"y{k}.npy", np.arange(100.0) + k)
spec = ss.RecordingSpec(id="m", tables=[ss.Table("t", columns=[ss.Column("time", "double", unit="s"), ss.Column("y", "double")],
    parts=[ss.Part(arrays={"time": ss.Range(k * 100, 1), "y": ss.Npy(folder / f"y{k}.npy")}) for k in range(parts)],
    x="time")])
resource.setrlimit(resource.RLIMIT_NOFILE, (128, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
for attempt in ("built", "opened"):
    with lightspeed.RecordingView(spec, cache_folder=folder / "cache") as view:
        frame = view.frame(*view.full_x_range(), width_px=4 * parts)
        assert np.nanmax(frame.y_max) == parts + 98, np.nanmax(frame.y_max)
        view.frame(0, parts * 100 / 2, width_px=50)
print("ok")
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX limits")
@pytest.mark.parametrize("levels", ["in memory", "on disk"])
def test_many_parts_under_a_low_limit_on_open_files(tmp_path: Path, levels: str) -> None:
    # 400 parts with at most 128 files open: each pyramid's file is closed
    # once read, or (a level kept in its file) one of at most 16 kept open.
    result = subprocess.run([sys.executable, "-c", textwrap.dedent(_MANY_PARTS), str(tmp_path), "400", levels],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip() == "ok"
