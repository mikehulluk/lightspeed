"""What a piece shows in an x range, at about so many buckets: `SeriesPiece.query`.

Zoomed out, the buckets come from the piece's pyramid; zoomed in far
enough, from its samples, which the piece reads and places on x.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .constants import MINMAX_DTYPE
from .pyramid import reduce_bits_to_buckets, reduce_block_to_buckets
from .status import MASK_DTYPE
from .timing import TimingProbeLike


@dataclass(frozen=True)
class QueryResult:
    """Points to draw: each the samples from `x_lo` to `x_hi`, at `x`, with
    their least and greatest value and (`missing`, status.py's bits) every
    kind of missing sample among them. A raw point is one sample (`x_lo ==
    x_hi == x`, `y_min == y_max`). Skipped samples, and buckets of nothing
    else, are left out, so the line joins across them. A NaN point is a
    break in the line."""

    x: np.ndarray
    y_min: np.ndarray
    y_max: np.ndarray
    missing: np.ndarray
    x_lo: np.ndarray
    x_hi: np.ndarray
    # The pyramid level the buckets came from; -1 for samples read.
    level: int
    from_cache: bool
    # True when every point is a sample, so the series is drawn as a line, not an envelope.
    raw: bool = False
    # Samples covered, before any reduction.
    sample_count: int = 0


def empty_result(sample_count: int = 0) -> QueryResult:
    empty = np.array([], dtype=MINMAX_DTYPE)
    return QueryResult(x=empty, y_min=empty, y_max=empty, missing=np.array([], dtype=MASK_DTYPE), x_lo=empty,
                       x_hi=empty, level=-1, from_cache=False, sample_count=sample_count)


def _result(x: np.ndarray, y_min: np.ndarray, y_max: np.ndarray, missing: np.ndarray, x_lo: np.ndarray,
            x_hi: np.ndarray, keep: np.ndarray, **rest: Any) -> QueryResult:
    if not keep.all():
        x, y_min, y_max, missing, x_lo, x_hi = (a[keep] for a in (x, y_min, y_max, missing, x_lo, x_hi))
    return QueryResult(x=x, y_min=y_min, y_max=y_max, missing=missing, x_lo=x_lo, x_hi=x_hi, **rest)


def _placed(piece: Any, first: np.ndarray, last: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(x, x_lo, x_hi) of buckets from their first and last sample's
    coordinate (or row): at the middle, spanning both."""
    first = np.asarray(first, dtype=np.float64)
    last = np.asarray(last, dtype=np.float64)
    return piece.x_of_coord((first + last) / 2.0), piece.x_of_coord(first), piece.x_of_coord(last)


def query(piece: Any, x_start: float, x_end: float, target_buckets: int,
          timing: TimingProbeLike | None = None) -> QueryResult:
    """`SeriesPiece.query`."""
    if not target_buckets >= 1:
        raise ValueError(f"target_buckets must be at least 1, not {target_buckets!r}")
    if x_start > x_end:
        raise ValueError(f"x_start ({x_start}) must be <= x_end ({x_end})")
    began = timing.start() if timing is not None else None
    pyramid = piece.pyramid
    first_row, stop_row = piece.rows
    i0, i1 = rows_for_x(piece, x_start, x_end)
    i0, i1 = max(first_row, i0), min(stop_row, i1)
    if i0 >= i1:
        result = empty_result()
    else:
        width = (i1 - i0) / target_buckets
        chunk = pyramid.chunk_size
        level = -1
        if width >= chunk:
            level = min(int(math.floor(math.log2(width))) - (chunk.bit_length() - 1), pyramid.n_levels - 1)
        result = _from_level(piece, level, i0, i1) if level >= 0 else _from_samples(piece, i0, i1, target_buckets)
    if timing is not None:
        timing.log("lightspeed.query", began, (("x_start", x_start), ("x_end", x_end),
                                               ("target_buckets", target_buckets), ("level", result.level),
                                               ("points", int(result.x.shape[0]))))
    return result


def _from_level(piece: Any, level: int, i0: int, i1: int) -> QueryResult:
    pyramid = piece.pyramid
    length = pyramid.source_length
    width = pyramid.chunk_size << level
    b0, b1 = i0 // width, -(-i1 // width)
    y_min, y_max, missing = (pyramid.read(level, name, b0, b1).copy() for name in ("y_min", "y_max", "missing"))
    if pyramid.irregular_x:
        first, last = pyramid.read(level, "x_min", b0, b1), pyramid.read(level, "x_max", b0, b1)
    else:
        first = np.arange(b0, b1, dtype=np.float64) * width
        last = np.minimum(first + width, length) - 1
    x, x_lo, x_hi = _placed(piece, first, last)
    # A bucket at either end that holds rows outside the piece is worked out
    # again from the piece's rows alone.
    first_row, stop_row = piece.rows
    for position in sorted({0, b1 - b0 - 1}):
        start = (b0 + position) * width
        stop = min(start + width, length)
        inside = max(start, first_row), min(stop, stop_row)
        if inside != (start, stop):
            (x[position], y_min[position], y_max[position], missing[position], x_lo[position],
             x_hi[position]) = summarise_rows(piece, *inside)
    return _result(x, y_min, y_max, missing, x_lo, x_hi, ~_only_skipped(y_min, missing), level=level,
                   from_cache=True, sample_count=i1 - i0)


def _only_skipped(y_min: np.ndarray, missing: np.ndarray) -> np.ndarray:
    """A bucket with no value and no missing sample held only skipped ones."""
    return np.isnan(y_min) & (missing == 0)


def summarise_rows(piece: Any, start: int, stop: int) -> tuple[float, float, float, int, float, float]:
    """(x, y_min, y_max, missing, x_lo, x_hi) of some rows as one bucket.

    Whole chunks are taken from level 0, so at most two chunks of samples are read.
    """
    pyramid = piece.pyramid
    chunk = pyramid.chunk_size
    first_chunk, stop_chunk = -(-start // chunk), stop // chunk
    ranges = [(start, first_chunk * chunk), (stop_chunk * chunk, stop)] if first_chunk < stop_chunk else [(start, stop)]
    parts = [_from_samples(piece, a, b, 1) for a, b in ranges if a < b]
    lows, highs, masks = [p.y_min for p in parts], [p.y_max for p in parts], [p.missing for p in parts]
    if first_chunk < stop_chunk:
        lows.append(pyramid.read(0, "y_min", first_chunk, stop_chunk))
        highs.append(pyramid.read(0, "y_max", first_chunk, stop_chunk))
        masks.append(pyramid.read(0, "missing", first_chunk, stop_chunk))
    low, high, mask = np.concatenate(lows), np.concatenate(highs), np.concatenate(masks)
    coords = piece.read_coords(start, start + 1)
    if coords is not None:
        first, last = coords[0], piece.read_coords(stop - 1, stop)[0]
    else:
        first, last = start, stop - 1
    x, x_lo, x_hi = _placed(piece, np.array([first]), np.array([last]))
    return (float(x[0]), float(np.fmin.reduce(low)) if low.size else np.nan,
            float(np.fmax.reduce(high)) if high.size else np.nan,
            int(np.bitwise_or.reduce(mask)) if mask.size else 0, float(x_lo[0]), float(x_hi[0]))


def _from_samples(piece: Any, i0: int, i1: int, target_buckets: int) -> QueryResult:
    values, bits, kept = piece.read_samples(i0, i1)
    coords = piece.read_coords(i0, i1)
    count = values.shape[0]
    places = coords.astype(np.float64) if coords is not None else np.arange(i0, i1, dtype=np.float64)
    if count <= target_buckets:
        x = piece.x_of_coord(places)
        return _result(x, values, values, bits, x, x, kept, level=-1, from_cache=False, raw=True,
                       sample_count=count)
    width = -(-count // target_buckets)
    y_min, y_max, x_min, x_max = reduce_block_to_buckets(values, places if coords is not None else None, width)
    missing = reduce_bits_to_buckets(bits, width)
    if coords is not None:
        first, last = x_min, x_max
    else:
        first = i0 + np.arange(len(y_min), dtype=np.float64) * width
        last = np.minimum(first + width, i1) - 1
    x, x_lo, x_hi = _placed(piece, first, last)
    return _result(x, y_min, y_max, missing, x_lo, x_hi, ~_only_skipped(y_min, missing), level=-1,
                   from_cache=False, sample_count=count)


def rows_for_x(piece: Any, x_start: float, x_end: float) -> tuple[int, int]:
    """The rows (first, after the last) of the pyramid whose x is in the range."""
    pyramid = piece.pyramid
    if not pyramid.irregular_x:
        return math.floor(piece.coord_of_x(x_start)), math.ceil(piece.coord_of_x(x_end)) + 1

    # The pyramid and the file hold coordinates: the range is mapped onto
    # them once, and level 0's per-chunk bounds find its chunks. Only the two
    # chunks at its ends are read, to make the rows exact, whatever the zoom.
    c0, c1 = piece.coord_of_x(x_start), piece.coord_of_x(x_end)
    x_min, x_max = pyramid.level0_x()
    chunk = pyramid.chunk_size
    chunk_lo = max(0, min(int(np.searchsorted(x_max, c0, side="left")), len(x_min) - 1))
    chunk_hi = max(chunk_lo, min(int(np.searchsorted(x_min, c1, side="right")), len(x_min)))
    i0, i1 = chunk_lo * chunk, min(chunk_hi * chunk, pyramid.source_length)
    if i0 >= i1:
        return i0, i1
    i0 += int(np.searchsorted(piece.read_coords(i0, min(i0 + chunk, i1)), c0, side="left"))
    tail = max(i1 - chunk, i0)
    return i0, tail + int(np.searchsorted(piece.read_coords(tail, i1), c1, side="right"))
