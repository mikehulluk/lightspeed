"""Asking a pyramid what is in an x range, at about so many buckets.

`query_range(handle, piece, ...)` reads the pyramid `handle` and, zoomed in
far enough, the samples themselves through `piece` (a `SeriesPiece`), which
also says where on x each sample goes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .constants import MINMAX_DTYPE
from .exceptions import UnsupportedQueryError
from .pyramid import reduce_bits_to_buckets, reduce_block_to_buckets
from .status import MASK_DTYPE
from .timing import TimingProbeLike


class Placement(Protocol):
    """What a query reads samples through: a `SeriesPiece`."""

    def read_samples(self, start: int, stop: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...

    def read_coords(self, start: int, stop: int) -> np.ndarray | None: ...

    def x_of_coord(self, coord: Any) -> Any: ...

    def coord_of_x(self, x: float) -> float: ...


@dataclass(frozen=True)
class QueryResult:
    x: np.ndarray
    y_min: np.ndarray
    y_max: np.ndarray
    level: int
    from_cache: bool
    # True when every point is an unreduced source sample (so y_min == y_max
    # and the series should be drawn as a plain line, not an envelope).
    raw: bool = False
    # Number of source samples covered by the query (before any reduction).
    sample_count: int = 0
    # Per point, the kinds of missing sample it stands for (status.py's bits):
    # for a raw point its own kind, for a bucket every kind it holds. Points
    # for skipped samples, and buckets of nothing but skipped samples, are
    # left out altogether, so the line joins across them.
    missing: np.ndarray | None = None
    # Per point, the x of the first and last sample it stands for: a raw
    # point's own x, a bucket's extent.
    x_lo: np.ndarray | None = None
    x_hi: np.ndarray | None = None


def _without_skipped(result_fields: dict, keep: np.ndarray) -> dict:
    if keep.all():
        return result_fields
    return {
        name: (value[keep] if isinstance(value, np.ndarray) and value.shape[:1] == keep.shape else value)
        for name, value in result_fields.items()
    }


def _skipped_buckets(y_min: np.ndarray, missing: np.ndarray) -> np.ndarray:
    """A bucket with no value and no missing sample held only skipped ones."""
    return np.isnan(y_min) & (missing == 0)


def _empty() -> QueryResult:
    empty = np.array([], dtype=MINMAX_DTYPE)
    return QueryResult(x=empty, y_min=empty, y_max=empty, level=-1, from_cache=False,
                       missing=np.array([], dtype=MASK_DTYPE), x_lo=empty, x_hi=empty)


def query_range(
    handle: Any,
    piece: Placement,
    x_start: float,
    x_end: float,
    target_buckets: int,
    *,
    rows: tuple[int, int] | None = None,
    timing: TimingProbeLike | None = None,
) -> QueryResult:
    """The samples from `x_start` to `x_end`, reduced to about `target_buckets` buckets.

    With `rows`, only the samples from the first row up to (not including) the
    second are seen. A cached bucket that also holds samples outside them is
    worked out again from the samples inside.
    """
    if target_buckets <= 0:
        raise UnsupportedQueryError("target_buckets must be positive")
    if x_start > x_end:
        raise UnsupportedQueryError(f"x_start ({x_start}) must be <= x_end ({x_end})")

    start = timing.start() if timing is not None else None
    length = handle.source_length
    i0, i1 = sample_index_range_for_x(handle, piece, x_start, x_end)
    first_row, stop_row = rows if rows is not None else (0, length)
    i0 = max(0, first_row, i0)
    i1 = min(length, stop_row, i1)
    if i0 >= i1:
        result = _empty()
    else:
        requested_samples = i1 - i0
        target_bucket_width = requested_samples / target_buckets

        log2_chunk = handle.chunk_size.bit_length() - 1
        if target_bucket_width >= handle.chunk_size:
            level = int(math.floor(math.log2(target_bucket_width) - log2_chunk))
            level = min(level, handle.n_levels - 1)
        else:
            level = -1

        if level >= 0:
            bucket_width = handle.chunk_size << level
            bucket_id0 = i0 // bucket_width
            bucket_id1 = -(-i1 // bucket_width)  # ceil division

            group = handle.level_group(level)
            y_min = np.asarray(group["y_min"][bucket_id0:bucket_id1])
            y_max = np.asarray(group["y_max"][bucket_id0:bucket_id1])
            missing = np.asarray(group["missing"][bucket_id0:bucket_id1])

            if handle.irregular_x:
                x_min = np.asarray(group["x_min"][bucket_id0:bucket_id1]).astype(np.float64)
                x_max = np.asarray(group["x_max"][bucket_id0:bucket_id1]).astype(np.float64)
                x = np.asarray(piece.x_of_coord((x_min + x_max) / 2.0), dtype=np.float64)
                x_lo = np.asarray(piece.x_of_coord(x_min), dtype=np.float64)
                x_hi = np.asarray(piece.x_of_coord(x_max), dtype=np.float64)
            else:
                ids = np.arange(bucket_id0, bucket_id1, dtype=np.float64)
                x = np.asarray(piece.x_of_coord((ids + 0.5) * bucket_width), dtype=np.float64)
                x_lo = np.asarray(piece.x_of_coord(ids * bucket_width), dtype=np.float64)
                x_hi = np.asarray(piece.x_of_coord(np.minimum((ids + 1) * bucket_width, length) - 1), dtype=np.float64)

            if rows is not None:
                for position in sorted({0, bucket_id1 - bucket_id0 - 1}):
                    bucket_start = (bucket_id0 + position) * bucket_width
                    bucket_stop = min(bucket_start + bucket_width, length)
                    start_row, end_row = max(bucket_start, first_row), min(bucket_stop, stop_row)
                    if (start_row, end_row) != (bucket_start, bucket_stop):
                        (x[position], y_min[position], y_max[position], missing[position], x_lo[position],
                         x_hi[position]) = summarise_rows(handle, piece, start_row, end_row)

            fields = _without_skipped(
                {"x": x, "y_min": y_min, "y_max": y_max, "missing": missing, "x_lo": x_lo, "x_hi": x_hi},
                ~_skipped_buckets(y_min, missing),
            )
            result = QueryResult(level=level, from_cache=True, sample_count=requested_samples, **fields)
        else:
            result = _raw_fallback(piece, i0, i1, target_buckets)

    if timing is not None and start is not None:
        timing.log(
            "lightspeed.query",
            start,
            (
                ("x_start", x_start),
                ("x_end", x_end),
                ("target_buckets", target_buckets),
                ("level", result.level),
                ("from_cache", result.from_cache),
                ("points", int(result.x.shape[0])),
            ),
        )

    return result


def summarise_rows(handle: Any, piece: Placement, start: int, stop: int) -> tuple[float, float, float, int, float, float]:
    """(x, y_min, y_max, missing, x_lo, x_hi) of some rows as one bucket.

    Whole chunks are taken from level 0, so at most two chunks of samples are read.
    """
    chunk = handle.chunk_size
    first_chunk, stop_chunk = -(-start // chunk), stop // chunk
    if first_chunk < stop_chunk:
        raw_ranges = [(start, first_chunk * chunk), (stop_chunk * chunk, stop)]
    else:
        raw_ranges = [(start, stop)]

    parts = [_raw_fallback(piece, a, b, 1) for a, b in raw_ranges if a < b]
    lows = [part.y_min for part in parts]
    highs = [part.y_max for part in parts]
    masks = [part.missing for part in parts]
    if first_chunk < stop_chunk:
        group = handle.level_group(0)
        lows.append(np.asarray(group["y_min"][first_chunk:stop_chunk]))
        highs.append(np.asarray(group["y_max"][first_chunk:stop_chunk]))
        masks.append(np.asarray(group["missing"][first_chunk:stop_chunk]))
    low, high = np.concatenate(lows), np.concatenate(highs)

    coords = piece.read_coords(start, start + 1)
    if coords is not None:
        first, last = float(coords[0]), float(piece.read_coords(stop - 1, stop)[0])
    else:
        first, last = float(start), float(stop - 1)
    return (
        float(piece.x_of_coord((first + last) / 2.0)),
        float(np.fmin.reduce(low)) if low.size else np.nan,
        float(np.fmax.reduce(high)) if high.size else np.nan,
        int(np.bitwise_or.reduce(np.concatenate(masks))) if masks else 0,
        float(piece.x_of_coord(first)),
        float(piece.x_of_coord(last)),
    )


def _raw_fallback(piece: Placement, i0: int, i1: int, target_buckets: int) -> QueryResult:
    values, bits, kept = piece.read_samples(i0, i1)
    coords = piece.read_coords(i0, i1)
    sample_count = values.shape[0]
    places = coords.astype(np.float64) if coords is not None else np.arange(i0, i1, dtype=np.float64)
    x = np.asarray(piece.x_of_coord(places), dtype=np.float64)

    if sample_count <= target_buckets:
        fields = _without_skipped(
            {"x": x, "y_min": values, "y_max": values, "missing": bits, "x_lo": x, "x_hi": x}, kept)
        return QueryResult(level=-1, from_cache=False, raw=True, sample_count=sample_count, **fields)

    bucket_width = -(-sample_count // target_buckets)  # ceil division
    y_min, y_max, x_min, x_max = reduce_block_to_buckets(values, places if coords is not None else None, bucket_width)
    missing = reduce_bits_to_buckets(bits, bucket_width)

    if coords is not None:
        bucket_x = np.asarray(piece.x_of_coord((x_min + x_max) / 2.0), dtype=np.float64)
        x_lo = np.asarray(piece.x_of_coord(x_min), dtype=np.float64)
        x_hi = np.asarray(piece.x_of_coord(x_max), dtype=np.float64)
    else:
        n_buckets = y_min.shape[0]
        firsts = np.arange(n_buckets, dtype=np.float64) * bucket_width
        lasts = np.minimum(firsts + bucket_width, sample_count) - 1
        bucket_x = np.asarray(piece.x_of_coord(i0 + (firsts + lasts + 1) / 2.0), dtype=np.float64)
        x_lo = np.asarray(piece.x_of_coord(i0 + firsts), dtype=np.float64)
        x_hi = np.asarray(piece.x_of_coord(i0 + lasts), dtype=np.float64)

    fields = _without_skipped(
        {"x": bucket_x, "y_min": y_min, "y_max": y_max, "missing": missing, "x_lo": x_lo, "x_hi": x_hi},
        ~_skipped_buckets(y_min, missing),
    )
    return QueryResult(level=-1, from_cache=False, sample_count=sample_count, **fields)


def sample_index_range_for_x(handle: Any, piece: Placement, x_start: float, x_end: float) -> tuple[int, int]:
    if not handle.irregular_x:
        i0 = math.floor(piece.coord_of_x(x_start))
        i1 = math.ceil(piece.coord_of_x(x_end)) + 1
        return i0, i1

    # The cache and the file hold raw coordinates; the axis range is mapped
    # back onto them once here, and every search below is in raw terms.
    x_start = piece.coord_of_x(x_start)
    x_end = piece.coord_of_x(x_end)

    # Level 0's per-chunk x bounds locate the range to chunk precision; the
    # top level's buckets are far too coarse (a handful per series) to zoom
    # into. Only the two boundary chunks then need their raw x read to make
    # the indexes exact, so the cost is bounded by 2 * chunk_size whatever
    # the zoom.
    x_min, x_max = level0_x_bounds(handle)
    chunk_size = handle.chunk_size

    chunk_lo = int(np.searchsorted(x_max, x_start, side="left"))
    chunk_hi = int(np.searchsorted(x_min, x_end, side="right"))
    chunk_lo = max(0, min(chunk_lo, len(x_min) - 1))
    chunk_hi = max(chunk_lo, min(chunk_hi, len(x_min)))

    i0 = chunk_lo * chunk_size
    i1 = min(chunk_hi * chunk_size, handle.source_length)
    if i0 >= i1:
        return i0, i1

    head = piece.read_coords(i0, min(i0 + chunk_size, i1))
    i0 += int(np.searchsorted(head, x_start, side="left"))
    tail_start = max(i1 - chunk_size, i0)
    tail = piece.read_coords(tail_start, i1)
    i1 = tail_start + int(np.searchsorted(tail, x_end, side="right"))
    return i0, i1


def level0_x_bounds(handle: Any) -> tuple[np.ndarray, np.ndarray]:
    """Level 0's (x_min, x_max) per chunk, read once per handle.

    One pair per chunk_size samples, so a few hundred KB for the largest
    series; cheap to keep and consulted on every pan and zoom.
    """
    bounds = handle._memo.get("level0_x_bounds")
    if bounds is None:
        group = handle.level_group(0)
        bounds = (np.asarray(group["x_min"]).astype(np.float64), np.asarray(group["x_max"]).astype(np.float64))
        handle._memo["level0_x_bounds"] = bounds
    return bounds
