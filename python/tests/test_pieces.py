"""lightspeed.pieces, and query_range over some rows: checked against the samples themselves."""

from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from lightspeed import PiecewiseView, SeriesPiece, SourceSpec, build_or_get_cache, close_cache, pyramid_in_memory, query_range
from lightspeed.exceptions import InvalidSourceSpecError
from lightspeed.mpl import ZoomSync, plot_pieces
from lightspeed.pieces import MemoryArraySource

N = 3000


@pytest.fixture
def values() -> np.ndarray:
    return np.random.default_rng(0).normal(size=N)


@pytest.fixture(params=["file", "memory"])
def series(request, tmp_path: Path, values: np.ndarray):
    if request.param == "memory":
        yield pyramid_in_memory(values, chunk_size=8)
        return
    with h5py.File(tmp_path / "s.h5", "w") as file:
        file["y"] = values
    spec = SourceSpec.uniform(tmp_path / "s.h5", "/y", x0=0.0, dx=1.0)
    handle, source = build_or_get_cache(spec, cache_dir=tmp_path / "cache", chunk_size=8), spec.open_y()
    yield handle, source
    source.close()
    close_cache(handle)


def test_rows_never_show_samples_outside_them(series, values) -> None:
    rng = np.random.default_rng(1)
    levels = set()
    for _ in range(300):
        start, stop = sorted(rng.choice(N + 1, 2, replace=False).tolist())
        piece = SeriesPiece(*series, rows=(start, stop), x0=float(start))
        result = query_range(piece.handle, piece, 0, N, int(rng.integers(1, 60)), rows=piece.rows)
        levels.add(result.level)
        # The extremes are those of exactly these rows, and every point is inside them.
        assert result.y_min.min() == values[start:stop].min()
        assert result.y_max.max() == values[start:stop].max()
        assert result.x.min() >= start and result.x.max() <= stop
        assert np.all(np.diff(result.x) > 0)
        assert result.sample_count == stop - start
    assert len(levels) > 4


def test_every_bucket_matches_its_samples(series, values) -> None:
    piece = SeriesPiece(*series, rows=(13, 2901), x0=13.0)
    result = query_range(piece.handle, piece, 0, N, 40, rows=piece.rows)
    width = 8 << result.level
    edges = [13, *range(width * (13 // width + 1), 2901, width), 2901]
    assert len(result.x) == len(edges) - 1
    for low, high, a, b in zip(result.y_min, result.y_max, edges[:-1], edges[1:], strict=True):
        assert (low, high) == (values[a:b].min(), values[a:b].max())


def test_a_query_without_rows_is_unchanged(series, values) -> None:
    piece = SeriesPiece(*series, rows=(0, N))
    whole = query_range(piece.handle, piece, 0, N, 30)
    limited = query_range(piece.handle, piece, 0, N, 30, rows=(0, N))
    np.testing.assert_array_equal(whole.y_min, limited.y_min)
    np.testing.assert_array_equal(whole.x[:-1], limited.x[:-1])


def test_pieces_are_placed_on_their_own(series, values) -> None:
    view = PiecewiseView([
        SeriesPiece(*series, rows=(100, 110), x0=0.0, dx=0.5),
        SeriesPiece(*series, rows=(2000, 2010), x0=50.0, dx=2.0),
    ])
    assert view.full_x_range() == (0.0, 68.0)
    frame = view.frame(*view.full_x_range(), width_px=1000)
    assert not frame.envelope
    gap = np.flatnonzero(np.isnan(frame.y_min))
    assert gap.tolist() == [10]
    np.testing.assert_allclose(np.delete(frame.x, gap), [*np.arange(10) * 0.5, *(50 + 2.0 * np.arange(10))])
    np.testing.assert_array_equal(np.delete(frame.y_min, gap), [*values[100:110], *values[2000:2010]])
    assert frame.label == "raw · 20 samples"


@pytest.mark.parametrize("seed", range(6))
def test_uneven_x(series, values, seed) -> None:
    rng = np.random.default_rng(seed)
    start, stop = 500, 2500
    x = np.cumsum(rng.uniform(0.1, 3.0, stop - start))
    view = PiecewiseView([SeriesPiece(*series, rows=(start, stop), x=x)])
    assert view.full_x_range() == (x[0], x[-1])
    for _ in range(40):
        a, b = np.sort(rng.uniform(x[0], x[-1], 2))
        inside = values[start:stop][(x >= a) & (x <= b)]
        frame = view.frame(a, b, width_px=int(rng.integers(5, 400)))
        if inside.size:
            assert frame.y_min.min() <= inside.min() and frame.y_max.max() >= inside.max()
        if not frame.envelope:
            # Zoomed in, the line goes on to the samples just outside the view.
            shown = (x >= a) & (x <= b)
            shown |= np.append(shown[1:], False) | np.insert(shown[:-1], 0, False)
            if inside.size:
                np.testing.assert_array_equal(frame.x, x[shown])
                np.testing.assert_array_equal(frame.y_min, values[start:stop][shown])


def test_a_spike_in_a_narrow_piece_is_visible(series, values) -> None:
    pieces = [SeriesPiece(*series, rows=(i * 10, i * 10 + 7), x0=i * 1000.0) for i in range(300)]
    view = PiecewiseView(pieces)
    frame = view.frame(0, 300_000, width_px=100)
    assert frame.envelope
    shown = np.concatenate([values[i * 10:i * 10 + 7] for i in range(300)])
    assert (np.nanmin(frame.y_min), np.nanmax(frame.y_max)) == (shown.min(), shown.max())
    # Each is as wide as one bucket.
    np.testing.assert_allclose(frame.x[1] - frame.x[0], 3000)
    assert view.frame(0, 300_000, width_px=100) is None


def test_a_single_sample_beside_a_band(series) -> None:
    view = PiecewiseView([SeriesPiece(*series, rows=(0, 2000)), SeriesPiece(*series, rows=(2500, 2501), x0=2500.0)])
    frame = view.frame(0, 3000, width_px=50)
    assert frame.envelope
    # The sample is given a width, so that it can be seen.
    assert np.flatnonzero(np.isnan(frame.y_min)).tolist() == [len(frame.x) - 3]


def test_missing_samples() -> None:
    values = np.arange(200.0)
    values[[20, 21, 150]] = np.nan
    handle, source = pyramid_in_memory(values, chunk_size=8)
    view = PiecewiseView([SeriesPiece(handle, source, rows=(0, 100)), SeriesPiece(handle, source, rows=(160, 200), x0=160.0)])
    near = view.frame(0, 200, width_px=1000)
    ((kind, (mark_x, _)),) = near.marks.items()
    assert mark_x.tolist() == [20, 21]
    far = view.frame(0, 200, width_px=5)
    assert far.envelope and list(far.rug) == [kind]


def test_an_empty_part_of_the_axis(series) -> None:
    view = PiecewiseView([SeriesPiece(*series, rows=(0, 10)), SeriesPiece(*series, rows=(10, 20), x0=100.0)])
    assert len(view.frame(40, 60, width_px=100).x) == 0


def test_bad_pieces(series, tmp_path) -> None:
    handle, source = series
    for options in ({"rows": (5, 5)}, {"rows": (0, N + 1)}, {"rows": (-1, 5)}, {"rows": (0, 5), "dx": 0.0},
                    {"rows": (0, 5), "x": np.arange(4.0)}):
        with pytest.raises(InvalidSourceSpecError):
            SeriesPiece(handle, source, **options)
    with pytest.raises(InvalidSourceSpecError, match="samples but"):
        SeriesPiece(handle, MemoryArraySource(np.arange(5.0)), rows=(0, 5))
    with pytest.raises(InvalidSourceSpecError, match="at least one"):
        PiecewiseView([])


def test_plot_pieces_follows_the_zoom_with_one_set_of_artists(series, values) -> None:
    fig, ax = plt.subplots()
    try:
        sync = plot_pieces(ax, [
            SeriesPiece(*series, rows=(0, 1000)), SeriesPiece(*series, rows=(1500, N), x0=1500.0),
        ], target_buckets=50, label="y")
        assert isinstance(sync, ZoomSync)
        assert len(ax.lines) == 2 and len(ax.collections) == 1
        assert ax.get_xlim() == (0, N - 1)
        ax.set_xlim(1600, 1620)
        line, _ = sync.lines
        np.testing.assert_array_equal(line.get_ydata(), values[1600:1621])
        assert len(ax.lines) == 2
        sync.disconnect()
        with pytest.raises(TypeError, match="or a view"):
            ZoomSync(ax, None, None)
    finally:
        plt.close(fig)


def test_a_bool_series() -> None:
    handle, source = pyramid_in_memory(np.arange(100) % 50 == 0, chunk_size=8)
    frame = PiecewiseView([SeriesPiece(handle, source, rows=(1, 100))]).frame(0, 100, width_px=4)
    assert frame.y_max.max() == 1.0 and frame.y_min.min() == 0.0
