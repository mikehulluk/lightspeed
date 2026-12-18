"""Level 2: blocks that each have their own measured sample period.

PROPOSAL (not built yet).

A logger's clock runs a little off its nominal period, so each block of
rows is placed on its own measured span: block k's rows are evenly spaced
from its first time, at its own period. (This is how BigO's server places
rows, `placeRows`: dating rows by count × the nominal period would drift.)

Each part's x is its own range, so a block costs two numbers, not a stored
time per row. `gap_over` says how far apart neighbouring rows may be before
a break is drawn: here 1.5 nominal periods, so blocks whose periods differ
slightly still join, and a lost block shows as a gap.

Run: uv run --with h5py python examples/l2/08_own_rate_per_block.py
"""

import tempfile
from pathlib import Path

import h5py
import numpy as np

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    # Three 30 s blocks at a nominal 400 Hz (2.5 ms), as measured.
    blocks = [("2026-12-18T09:00:00Z",        "2.5031 ms", 11_988),
              ("2026-12-18T09:00:30.0066Z",   "2.5029 ms", 11_988),
              ("2026-12-18T09:01:30.0201Z",   "2.5030 ms", 11_988)]   # one block lost before this
    with h5py.File(folder / "node-17.h5", "w") as f:
        f["accel"] = np.random.default_rng(1).normal(size=3 * 11_988).astype(np.float32)

    parts, row = [], 0
    for start, period, rows in blocks:
        parts.append(ss.Part(arrays={
            "time": ss.Range(start, period),
            # One dataset holding every block; each part reads its own rows.
            "accel": ss.Hdf5(folder / "node-17.h5", "/accel", rows=(row, row + rows))}))
        row += rows

    spec = ss.RecordingSpec(id="node-17", tables=[ss.Table(
        "accel", x="time", gap_over="3.75 ms",
        columns=[ss.Column("time", "datetime"), ss.Column("accel", "double", unit="m/s2")],
        parts=parts)]).checked()

    with spec.open() as recording:
        for part in recording.table_of("accel").parts():
            print(part.x.read_range(0, 2), part.joins_previous)
        # ['09:00:00.0000000' '09:00:00.0025031']  False  (first part)
        # ['09:00:30.0066000' '09:00:30.0091029']  True   (30.0066 s − last row 30.0047 s < 3.75 ms)
        # ['09:01:30.0201000' '09:01:30.0226030']  False  (a block is missing: a gap)

    # Another node at 20 Hz goes in its own table: one table per rate, each
    # with its own x, lined up on the clock.
