"""Without matplotlib: RecordingView says what to draw, for any tool.

See doc/seriessource.md, section 13.2.

RecordingView(spec, column) is what plot_series draws from, with no
matplotlib: ask it for a Frame of the view on every pan and zoom. Its pieces
are SeriesPieces, one per part, which other tools (timeseries.basis) also
make for arrays in memory with SeriesPiece.in_memory, or take for some
parts only with part_pieces.

Run: uv run python examples/seriessource/09_without_matplotlib.py
"""

import dataclasses
import tempfile
from pathlib import Path

import numpy as np

import lightspeed
import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    np.save(folder / "y.npy", np.sin(np.arange(1_000_000) / 1000))
    spec = ss.from_npy(folder / "y.npy", step="1 ms")

    with lightspeed.RecordingView(spec, cache_folder=folder / "cache") as view:
        print(view.axis_kind)                       # elapsed s
        x0, x1 = view.full_x_range()
        frame = view.frame(x0, x1, width_px=800)
        print(frame.envelope, len(frame.x))         # True 977
        frame = view.frame(10.0, 10.5, width_px=800)
        print(frame.envelope, len(frame.x))         # False 501: raw samples
        print(view.frame(10.0, 10.5, width_px=800))  # None: nothing has changed

    # Some parts only, by number: {part number: SeriesPiece}, and what closes
    # their files, which a PiecewiseView calls when it is closed.
    pieces, close = lightspeed.part_pieces(spec, parts=[0], cache_folder=folder / "cache")
    with lightspeed.PiecewiseView(list(pieces.values()), closes=[close]) as view:
        print(pieces[0].part, view.full_x_range())  # 0 (0.0, 999.999)

    # Arrays in memory: a pyramid with no file, placed by x0 and dx.
    values = np.repeat([0.0, 1.0], 50_000)
    piece = lightspeed.SeriesPiece.in_memory(values, dx=0.001)
    later = dataclasses.replace(piece, x0=200.0)    # shares the pyramid
    view = lightspeed.PiecewiseView([piece, later])
    print(view.full_x_range())                      # (0.0, 299.999)
    frame = view.frame(0.0, 300.0, width_px=100)
    print(np.nanmin(frame.y_min), np.nanmax(frame.y_max))   # 0.0 1.0
