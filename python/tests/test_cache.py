"""Pyramid files in the cache folder: schema 4, named by key, capped."""

from __future__ import annotations

import math
import os
from pathlib import Path

import h5py
import numpy as np
import pytest
from conftest import irregular_spec, npy_spec

import lightspeed
from lightspeed import NonMonotonicXError
from lightspeed.cache import get_or_build, open_cache
from lightspeed.constants import SCHEMA_VERSION


def test_level_zero_holds_each_chunks_extremes(tmp_path: Path, view_of) -> None:
    values = np.arange(37, dtype=np.float64)
    handle = view_of(npy_spec(tmp_path, values), chunk_size=4).pieces[0].handle
    assert handle.source_length == 37 and handle.chunk_size == 4 and handle.irregular_x is False
    y_min = np.asarray(handle.level_group(0)["y_min"])
    y_max = np.asarray(handle.level_group(0)["y_max"])
    assert y_min.shape[0] == math.ceil(37 / 4)
    for bucket in range(len(y_min)):
        chunk = values[bucket * 4:(bucket + 1) * 4]
        assert (y_min[bucket], y_max[bucket]) == (chunk.min(), chunk.max())


def test_an_irregular_pyramid_keeps_x_extremes(tmp_path: Path, view_of) -> None:
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.uniform(0.5, 2.0, size=25))
    handle = view_of(irregular_spec(tmp_path, x, rng.normal(size=25)), "y", chunk_size=4).pieces[0].handle
    assert handle.irregular_x is True
    np.testing.assert_array_equal(handle.level_group(0)["x_min"][:2], [x[0], x[4]])
    for level in range(handle.n_levels):
        assert {"x_min", "x_max"} <= set(handle.level_group(level))


def test_the_file_is_named_by_its_key_and_has_no_memo(tmp_path: Path, view_of) -> None:
    spec = npy_spec(tmp_path, np.arange(100.0))
    [key] = lightspeed.pyramid_keys(spec, chunk_size=8)
    handle = view_of(spec, chunk_size=8).pieces[0].handle
    assert handle.path == tmp_path / "cache" / f"{key}.h5" and len(key) == 32
    assert sorted(p.name for p in (tmp_path / "cache").iterdir() if p.is_file()) == [f"{key}.h5"]
    attrs = handle._h5.attrs
    assert attrs["schema_version"] == SCHEMA_VERSION == 4 and attrs["key"] == key
    assert attrs["source_path_hint"].endswith("y.npy")


def test_a_corrupt_or_old_file_is_built_again(tmp_path: Path, view_of) -> None:
    spec = npy_spec(tmp_path, np.arange(100.0))
    [key] = lightspeed.pyramid_keys(spec, chunk_size=8)
    path = tmp_path / "cache" / f"{key}.h5"
    view_of(spec, chunk_size=8).close()
    with h5py.File(path, "a") as file:
        del file["/levels/0/y_max"]
    assert open_cache(tmp_path / "cache", key) is None
    view = view_of(spec, chunk_size=8)
    assert "y_max" in view.pieces[0].handle.level_group(0)
    view.close()
    with h5py.File(path, "a") as file:
        file.attrs["schema_version"] = 3
    assert open_cache(tmp_path / "cache", key) is None
    assert view_of(spec, chunk_size=8).pieces[0].handle._h5.attrs["schema_version"] == 4


def test_progress_counts_the_rows_built_and_a_hit_reports_nothing(tmp_path: Path, view_of, monkeypatch) -> None:
    monkeypatch.setattr("lightspeed.recording.STREAM_BLOCK", 1024)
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
    with pytest.raises(NonMonotonicXError, match="row 25's x is less than"):
        view_of(irregular_spec(tmp_path, x, np.arange(40.0)), "y", chunk_size=4)
    # Nothing half-built is left for a later call to pick up.
    assert not list((tmp_path / "cache").glob("*.h5"))

    monkeypatch.setattr("lightspeed.recording.STREAM_BLOCK", 32)
    x = np.arange(64, dtype=np.float64)
    x[32] = 30.5  # the first row of the second block steps back
    with pytest.raises(NonMonotonicXError, match="row 32's"):
        view_of(irregular_spec(tmp_path, x, np.arange(64.0)), "y", chunk_size=4)


def test_chunk_size_is_a_power_of_two(tmp_path: Path, view_of) -> None:
    with pytest.raises(lightspeed.InvalidSeriesError, match="power of two"):
        view_of(npy_spec(tmp_path, np.arange(10.0)), chunk_size=12)


def test_the_cache_limit(tmp_path: Path, view_of) -> None:
    assert lightspeed.cache_limit() == 10_000_000_000
    with pytest.raises(ValueError):
        lightspeed.cache_limit(-1)
    paths, specs = [], []
    for k in range(4):
        folder = tmp_path / f"s{k}"
        folder.mkdir()
        specs.append(npy_spec(folder, np.random.default_rng(k).normal(size=20_000)))
        view = view_of(specs[-1], chunk_size=8)
        paths.append(view.pieces[0].handle.path)
        view.close()
        os.utime(paths[-1], ns=(k * 10**9, k * 10**9))  # opened in this order
    sizes = [p.stat().st_size for p in paths]
    # Room for two: building a fifth removes the three opened longest ago.
    lightspeed.cache_limit(sum(sizes[2:]) + max(sizes) + 100)
    folder = tmp_path / "s4"
    folder.mkdir()
    newest = view_of(npy_spec(folder, np.random.default_rng(9).normal(size=20_000)), chunk_size=8).pieces[0].handle.path
    assert [p.exists() for p in paths] == [False, False, True, True] and newest.exists()
    # Opening a pyramid counts as using it.
    view_of(specs[2], chunk_size=8)
    assert paths[2].stat().st_mtime > paths[3].stat().st_mtime


def test_the_one_just_built_is_kept_even_over_the_limit(tmp_path: Path, view_of) -> None:
    lightspeed.cache_limit(0)
    handle = view_of(npy_spec(tmp_path, np.arange(1000.0)), chunk_size=8).pieces[0].handle
    assert handle.path.exists()


def test_get_or_build_checks_the_rows(tmp_path: Path) -> None:
    def blocks():
        yield np.arange(5.0), None, np.zeros(5, np.uint32)
    with pytest.raises(lightspeed.InvalidSeriesError, match="gave 5 rows, not 6"):
        get_or_build(tmp_path, "k" * 32, blocks, length=6, chunk_size=4, dtype=np.dtype("f8"), x_dtype=None)
    handle = get_or_build(tmp_path, "k" * 32, blocks, length=5, chunk_size=4, dtype=np.dtype("f8"), x_dtype=None)
    handle.close()
    assert (tmp_path / f"{'k' * 32}.h5").exists()
