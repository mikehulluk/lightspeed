"""Two processes building one pyramid take turns: the second finds the first's.

The test starts a real second process, since the lock is only meant to hold
between processes: two windows on one recording, or an app and a script.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import time
from pathlib import Path

import h5py
import numpy as np
import seriessource as ss

import lightspeed
from lightspeed.cache import _lock


def _open_in_process(npy: str, cache_folder: str, results: "multiprocessing.Queue") -> None:
    reports: list[tuple[int, int]] = []
    spec = ss.from_npy(npy, step="1 s").checked()
    with lightspeed.RecordingView(spec, cache_folder=cache_folder, progress=lambda d, t: reports.append((d, t))) as view:
        results.put((_built_at(view), reports))


def _built_at(view) -> str:
    with h5py.File(view.pieces[0].pyramid.path, "r") as file:
        return str(file.attrs["built_at"])


def test_a_second_process_waits_for_the_build_and_then_finds_it(tmp_path: Path, monkeypatch) -> None:
    np.save(tmp_path / "y.npy", np.arange(200.0))
    spec = ss.from_npy(tmp_path / "y.npy", step="1 s").checked()
    [key] = lightspeed.pyramid_keys(spec)
    cache_folder = tmp_path / "cache"
    cache_folder.mkdir()

    context = multiprocessing.get_context("spawn")
    results: multiprocessing.Queue = context.Queue()
    with _lock(cache_folder, f"build-{key[:16]}"):
        # This process stands in for one mid-build: it holds the pyramid's
        # lock, and the other process has to wait for it.
        other = context.Process(target=_open_in_process, args=(str(tmp_path / "y.npy"), str(cache_folder), results))
        other.start()
        time.sleep(1.5)
        assert other.is_alive() and results.empty()
        # The build finishes here, under the lock already held, while the
        # other waits.
        monkeypatch.setattr("lightspeed.cache._lock", lambda *_: contextlib.nullcontext())
        with lightspeed.RecordingView(spec, cache_folder=cache_folder) as view:
            built_at = _built_at(view)

    other.join(timeout=60)
    assert other.exitcode == 0
    other_built_at, reports = results.get(timeout=5)
    # It opened the file this process wrote rather than building its own,
    # and so built nothing.
    assert other_built_at == built_at
    assert reports == []
    assert [p.name for p in cache_folder.glob("*.h5")] == [f"{key}.h5"]
