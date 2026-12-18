from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from conftest import irregular_spec, npy_spec

import lightspeed
from lightspeed.query import rows_for_x

_views = []


@pytest.fixture(autouse=True)
def _close_views():
    yield
    while _views:
        _views.pop().close()


def _piece(spec, tmp_path: Path, chunk_size: int):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("lightspeed.constants._CHUNK_SIZE", chunk_size)
        view = lightspeed.RecordingView(spec, cache_dir=tmp_path / "cache")
    _views.append(view)
    return view.pieces[0]


def _build_uniform_handle(tmp_path: Path, n: int = 4096, chunk_size: int = 8):
    values = np.arange(n, dtype=np.float64)
    piece = _piece(npy_spec(tmp_path, values), tmp_path, chunk_size)
    return piece, piece.pyramid, values


def test_level_selection_picks_expected_level(tmp_path: Path) -> None:
    spec, handle, values = _build_uniform_handle(tmp_path, n=8192, chunk_size=8)
    # chunk_size=8 -> level widths: 8, 16, 32, ...
    # target_bucket_width just below 16 should still select level 0 (8 <= width < 16)
    result = spec.query(0, 8191, 8192 // 15)
    assert result.level == 0

    # target_bucket_width >= 16 should select level 1
    result = spec.query(0, 8191, 8192 // 16)
    assert result.level == 1


def test_level_zero_range_covers_requested_span(tmp_path: Path) -> None:
    spec, handle, values = _build_uniform_handle(tmp_path, n=100, chunk_size=8)
    result = spec.query(10, 20, 1)
    assert result.level == 0
    # Buckets are chunk-aligned; requested [10, 20] must be fully covered.
    assert result.x.min() - 4 <= 10
    assert result.x.max() + 4 >= 20


def test_raw_fallback_returns_exact_samples_when_small(tmp_path: Path) -> None:
    spec, handle, values = _build_uniform_handle(tmp_path, n=100, chunk_size=64)
    result = spec.query(0, 9, 10_000)
    assert result.level == -1
    assert result.from_cache is False
    np.testing.assert_array_equal(result.y_min, result.y_max)


def test_raw_fallback_thins_when_still_too_large(tmp_path: Path) -> None:
    spec, handle, values = _build_uniform_handle(tmp_path, n=100, chunk_size=64)
    result = spec.query(0, 63, 8)
    assert result.level == -1
    assert result.from_cache is False
    assert result.y_min.shape[0] <= 8
    assert np.any(result.y_min < result.y_max)


def test_empty_range_returns_empty_result(tmp_path: Path) -> None:
    spec, handle, values = _build_uniform_handle(tmp_path, n=100, chunk_size=8)
    result = spec.query(500, 600, 10)
    assert result.x.shape[0] == 0


def test_invalid_range_raises(tmp_path: Path) -> None:
    spec, handle, values = _build_uniform_handle(tmp_path, n=100, chunk_size=8)
    with pytest.raises(ValueError):
        spec.query(50, 10, 10)


def test_irregular_x_index_range_boundaries(tmp_path: Path) -> None:
    values = np.arange(40, dtype=np.float64)
    x_values = np.arange(40, dtype=np.float64) * 2.0  # 0, 2, 4, ..., 78
    spec = _piece(irregular_spec(tmp_path, x_values, values), tmp_path, 4)
    i0, i1 = rows_for_x(spec, 4.0, 20.0)
    assert i0 == 2  # sample index 2 has x=4.0
    assert i1 == 11  # sample index 10 has x=20.0, and the range is half-open

    # Bounds that fall between samples still bracket exactly the samples inside them.
    assert rows_for_x(spec, 4.5, 19.5) == (3, 10)
    # An empty span between two samples yields an empty range.
    i0, i1 = rows_for_x(spec, 4.5, 5.5)
    assert i0 >= i1


def _build_irregular_handle(tmp_path: Path, n: int, chunk_size: int):
    rng = np.random.default_rng(1)
    x_values = np.cumsum(rng.uniform(0.5, 1.5, size=n))
    values = np.sin(x_values)
    piece = _piece(irregular_spec(tmp_path, x_values, values), tmp_path, chunk_size)
    return piece, piece.pyramid, x_values


def test_irregular_x_zoomed_in_query_reaches_raw_samples(tmp_path: Path) -> None:
    spec, cache_handle, x_values = _build_irregular_handle(tmp_path, n=100_000, chunk_size=64)
    # Deep inside the series, a span of ~20 samples: nothing coarser than
    # the samples themselves should come back.
    x_start, x_end = float(x_values[50_000]), float(x_values[50_020])
    result = spec.query(x_start, x_end, 1000)
    assert result.raw is True
    assert result.sample_count == 21
    np.testing.assert_array_equal(result.x, x_values[50_000:50_021])


def test_irregular_x_index_lookup_reads_only_boundary_chunks(tmp_path: Path, monkeypatch) -> None:
    spec, cache_handle, x_values = _build_irregular_handle(tmp_path, n=100_000, chunk_size=64)
    reads: list[int] = []
    original = spec.x_source.read_range

    def counting_read_range(start, end):
        reads.append(end - start)
        return original(start, end)

    monkeypatch.setattr(spec.x_source, "read_range", counting_read_range)
    # Zoomed all the way out: the whole series is in range, but locating
    # it must not read the whole x array.
    rows_for_x(spec, float(x_values[0]), float(x_values[-1]))
    assert reads and max(reads) <= 64
