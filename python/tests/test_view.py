"""What to draw, without a plotting library: RecordingView and lightspeed.view."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import seriessource as ss
from conftest import npy_spec

from lightspeed import Frame, query_range
from lightspeed.status import FIRST_DECLARED_KIND, NAN_KIND
from lightspeed.view import DEFAULT_TARGET_BUCKETS, missing_sample_marks

CODES = [ss.StatusCode(0, "valid", label="ok"), ss.StatusCode(1, "skip", label="skip"),
         ss.StatusCode(2, "absent", label="gone")]


def _uniform(tmp_path: Path, view_of, values: np.ndarray, chunk_size: int = 8, status: np.ndarray | None = None,
             **options):
    return view_of(npy_spec(tmp_path, values, status=status, codes=CODES), chunk_size=chunk_size, **options)


def test_zoomed_out_is_an_envelope_and_zoomed_in_is_the_raw_line(tmp_path: Path, view_of) -> None:
    view = _uniform(tmp_path, view_of, np.sin(np.linspace(0, 20, 4096)))
    out = view.frame(*view.full_x_range(), width_px=50)
    assert out is not None and out.envelope and out.label.startswith("min/max")
    assert len(out.x) <= 2 * 50
    assert np.all(out.y_min <= out.y_max)

    near = view.frame(100, 120, width_px=50)
    assert near is not None and not near.envelope and near.label.startswith("raw")
    np.testing.assert_array_equal(near.y_min, near.y_max)


def test_asking_again_for_the_same_view_returns_none(tmp_path: Path, view_of) -> None:
    view = _uniform(tmp_path, view_of, np.arange(1000.0))
    assert view.frame(0, 500, width_px=100) is not None
    assert view.frame(0, 500, width_px=100) is None
    assert view.frame(0, 500, width_px=100, force=True) is not None
    # A new width is a new view.
    assert view.frame(0, 500, width_px=200) is not None


def test_buckets_follow_the_width_up_to_the_cap(tmp_path: Path, view_of) -> None:
    view = _uniform(tmp_path, view_of, np.arange(100.0))
    assert view.buckets_for(640.7) == 640
    assert view.buckets_for(None) == DEFAULT_TARGET_BUCKETS
    assert view.buckets_for(0) == DEFAULT_TARGET_BUCKETS
    capped = view_of(npy_spec(tmp_path, np.arange(100.0)), chunk_size=8, target_buckets=50)
    assert capped.buckets_for(640) == 50


def test_missing_samples_are_marks_zoomed_in_and_rug_zoomed_out(tmp_path: Path, view_of) -> None:
    values = np.arange(4096.0)
    values[1000] = np.nan
    status = np.zeros(4096, dtype=np.uint8)
    status[3000] = 2  # absent: the first declared missing kind
    view = _uniform(tmp_path, view_of, values, status=status)
    out = view.frame(*view.full_x_range(), width_px=64)
    assert out is not None and out.envelope
    assert out.marks == {}
    assert set(out.rug) == {NAN_KIND, FIRST_DECLARED_KIND}
    (nan_x,) = out.rug[NAN_KIND]
    assert abs(nan_x - 1000) < 4096 / 32

    near = view.frame(990, 1010, width_px=64)
    assert near is not None and not near.envelope and near.rug == {}
    mx, my = near.marks[NAN_KIND]
    # At the missing sample's x, at the height of the last good one.
    np.testing.assert_array_equal(mx, [1000.0])
    np.testing.assert_array_equal(my, [999.0])


def test_frame_of_a_result_matches_the_view(tmp_path: Path, view_of) -> None:
    view = _uniform(tmp_path, view_of, np.cos(np.linspace(0, 9, 2048)))
    piece = view.pieces[0]
    frame = Frame.of(query_range(piece.handle, piece, 0, 2047, 40))
    viewed = view.frame(0, 2047, width_px=40)
    assert viewed is not None
    np.testing.assert_array_equal(frame.x, viewed.x)
    np.testing.assert_array_equal(frame.y_max, viewed.y_max)


def test_missing_sample_marks_before_the_first_good_sample() -> None:
    mx, my = missing_sample_marks(np.arange(4.0), np.array([np.nan, 5.0, np.nan, 7.0]))
    np.testing.assert_array_equal(mx, [0.0, 2.0])
    np.testing.assert_array_equal(my, [5.0, 5.0])


_BLOCK_MATPLOTLIB = """
import sys
class _Block:
    def find_spec(self, name, path=None, target=None):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
sys.meta_path.insert(0, _Block())
"""


def _run_without_matplotlib(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", _BLOCK_MATPLOTLIB + textwrap.dedent(code)],
        capture_output=True,
        text=True,
    )


def test_the_core_needs_no_matplotlib(tmp_path: Path) -> None:
    result = _run_without_matplotlib(
        f"""
        import sys, numpy as np
        import lightspeed, seriessource as ss
        np.save({str(tmp_path / "y.npy")!r}, np.arange(10000.0))
        spec = ss.from_npy({str(tmp_path / "y.npy")!r}, step="1 s")
        with lightspeed.RecordingView(spec, cache_dir={str(tmp_path / "cache")!r}) as view:
            frame = view.frame(0, 9999, width_px=100)
        assert frame is not None and len(frame.x) > 0
        assert not any(m == "matplotlib" or m.startswith("matplotlib.") for m in sys.modules)
        print("ok")
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_plot_series_without_matplotlib_says_what_to_install() -> None:
    result = _run_without_matplotlib(
        """
        import lightspeed
        try:
            lightspeed.plot_series
        except ImportError as error:
            print(error)
        """
    )
    assert result.returncode == 0, result.stderr
    assert 'pip install "lightspeed-series[mpl]"' in result.stdout
