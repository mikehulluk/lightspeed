from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .cache import CacheHandle, SourceSpec
from .constants import MINMAX_DTYPE
from .exceptions import UnsupportedQueryError
from .pyramid import nan_bits, reduce_bits_to_buckets, reduce_block_to_buckets
from .status import MASK_DTYPE, SKIP
from .timing import TimingProbeLike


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


def query_range(
    handle: CacheHandle,
    spec: SourceSpec,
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

    i0, i1 = sample_index_range_for_x(handle, spec, x_start, x_end)
    first_row, stop_row = rows if rows is not None else (0, handle.source_length)
    i0 = max(0, first_row, i0)
    i1 = min(handle.source_length, stop_row, i1)
    if i0 >= i1:
        empty = np.array([], dtype=MINMAX_DTYPE)
        result = QueryResult(
            x=empty, y_min=empty, y_max=empty, level=-1, from_cache=False, missing=np.array([], dtype=MASK_DTYPE)
        )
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
                x_min = np.asarray(group["x_min"][bucket_id0:bucket_id1])
                x_max = np.asarray(group["x_max"][bucket_id0:bucket_id1])
                x = spec.x_of_coord((x_min.astype(np.float64) + x_max.astype(np.float64)) / 2.0)
            else:
                centers = (np.arange(bucket_id0, bucket_id1, dtype=np.float64) + 0.5) * bucket_width
                x = spec.x_of_coord(centers)

            if rows is not None:
                for position in sorted({0, bucket_id1 - bucket_id0 - 1}):
                    bucket_start = (bucket_id0 + position) * bucket_width
                    bucket_stop = bucket_start + bucket_width
                    start_row, end_row = max(bucket_start, first_row), min(bucket_stop, stop_row)
                    if (start_row, end_row) != (bucket_start, bucket_stop):
                        x[position], y_min[position], y_max[position], missing[position] = summarise_rows(
                            handle, spec, start_row, end_row
                        )

            fields = _without_skipped(
                {"x": x, "y_min": y_min, "y_max": y_max, "missing": missing}, ~_skipped_buckets(y_min, missing)
            )
            result = QueryResult(level=level, from_cache=True, sample_count=requested_samples, **fields)
        else:
            result = _raw_fallback(handle, spec, i0, i1, target_buckets)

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


def summarise_rows(handle: CacheHandle, spec: SourceSpec, start: int, stop: int) -> tuple[float, float, float, int]:
    """(x, y_min, y_max, missing) of some rows as one bucket.

    Whole chunks are taken from level 0, so at most two chunks of samples are read.
    """
    chunk = handle.chunk_size
    first_chunk, stop_chunk = -(-start // chunk), stop // chunk
    if first_chunk < stop_chunk:
        raw_ranges = [(start, first_chunk * chunk), (stop_chunk * chunk, stop)]
    else:
        raw_ranges = [(start, stop)]

    parts = [_raw_fallback(handle, spec, a, b, 1) for a, b in raw_ranges if a < b]
    lows = [part.y_min for part in parts]
    highs = [part.y_max for part in parts]
    masks = [part.missing for part in parts]
    if first_chunk < stop_chunk:
        group = handle.level_group(0)
        lows.append(np.asarray(group["y_min"][first_chunk:stop_chunk]))
        highs.append(np.asarray(group["y_max"][first_chunk:stop_chunk]))
        masks.append(np.asarray(group["missing"][first_chunk:stop_chunk]))
    low, high = np.concatenate(lows), np.concatenate(highs)

    if handle.irregular_x:
        x_array = spec.open_x()
        assert x_array is not None
        try:
            first_x, last_x = x_array.read_range(start, start + 1)[0], x_array.read_range(stop - 1, stop)[0]
        finally:
            x_array.close()
        x = spec.x_of_coord((float(first_x) + float(last_x)) / 2.0)
    else:
        x = spec.x_of_coord((start + stop) / 2.0)
    return (
        float(x),
        float(np.fmin.reduce(low)) if low.size else np.nan,
        float(np.fmax.reduce(high)) if high.size else np.nan,
        int(np.bitwise_or.reduce(np.concatenate(masks))) if masks else 0,
    )


def _raw_fallback(
    handle: CacheHandle,
    spec: SourceSpec,
    i0: int,
    i1: int,
    target_buckets: int,
) -> QueryResult:
    y_array = spec.open_y()
    try:
        y_raw = y_array.read_range(i0, i1)
    finally:
        y_array.close()

    status_array = spec.open_status()
    if status_array is not None:
        try:
            kinds, bits, y_values = spec.bits_and_values(y_raw, status_array.read_range(i0, i1))
        finally:
            status_array.close()
        not_skipped = kinds != SKIP
    else:
        bits = nan_bits(y_raw)
        y_values = y_raw.astype(MINMAX_DTYPE, copy=False)
        not_skipped = np.ones(y_raw.shape[0], dtype=bool)

    x_raw = None
    x_array = spec.open_x()
    if x_array is not None:
        try:
            x_raw = x_array.read_range(i0, i1)
        finally:
            x_array.close()

    sample_count = y_raw.shape[0]

    if x_raw is not None:
        x = spec.x_of_coord(x_raw.astype(np.float64, copy=False))
    else:
        x = spec.x_of_coord(np.arange(i0, i1, dtype=np.float64))

    if sample_count <= target_buckets:
        fields = _without_skipped({"x": x, "y_min": y_values, "y_max": y_values, "missing": bits}, not_skipped)
        return QueryResult(level=-1, from_cache=False, raw=True, sample_count=sample_count, **fields)

    bucket_width = -(-sample_count // target_buckets)  # ceil division
    y_min, y_max, x_min, x_max = reduce_block_to_buckets(y_values, x_raw, bucket_width)
    missing = reduce_bits_to_buckets(bits, bucket_width)

    if x_raw is not None and x_min is not None and x_max is not None:
        bucket_x = spec.x_of_coord((x_min.astype(np.float64) + x_max.astype(np.float64)) / 2.0)
    else:
        n_buckets = y_min.shape[0]
        bucket_centers = (np.arange(n_buckets, dtype=np.float64) + 0.5) * bucket_width
        # The last bucket can be shorter than the others.
        bucket_centers[-1] = ((n_buckets - 1) * bucket_width + sample_count) / 2.0
        bucket_x = spec.x_of_coord(i0 + bucket_centers)

    fields = _without_skipped(
        {"x": bucket_x, "y_min": y_min, "y_max": y_max, "missing": missing}, ~_skipped_buckets(y_min, missing)
    )
    return QueryResult(level=-1, from_cache=False, sample_count=sample_count, **fields)


def full_x_range(handle: CacheHandle, spec: SourceSpec) -> tuple[float, float]:
    if handle.source_length == 0:
        return (0.0, 1.0)

    if not handle.irregular_x:
        return (float(spec.x_of_coord(0)), float(spec.x_of_coord(handle.source_length - 1)))

    top_level = handle.n_levels - 1
    group = handle.level_group(top_level)
    x_min = np.asarray(group["x_min"])
    x_max = np.asarray(group["x_max"])
    return (float(spec.x_of_coord(float(x_min[0]))), float(spec.x_of_coord(float(x_max[-1]))))


def sample_index_range_for_x(
    handle: CacheHandle,
    spec: SourceSpec,
    x_start: float,
    x_end: float,
) -> tuple[int, int]:
    if not handle.irregular_x:
        i0 = math.floor(spec.coord_of_x(x_start))
        i1 = math.ceil(spec.coord_of_x(x_end)) + 1
        return i0, i1

    # The cache and the file hold raw coordinates; the axis range is mapped
    # back onto them once here, and every search below is in raw terms.
    x_start = spec.coord_of_x(x_start)
    x_end = spec.coord_of_x(x_end)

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

    x_array = spec.open_x()
    if x_array is None:
        return i0, i1
    try:
        head = x_array.read_range(i0, min(i0 + chunk_size, i1))
        i0 += int(np.searchsorted(head, x_start, side="left"))
        tail_start = max(i1 - chunk_size, i0)
        tail = x_array.read_range(tail_start, i1)
        i1 = tail_start + int(np.searchsorted(tail, x_end, side="right"))
    finally:
        x_array.close()
    return i0, i1


def level0_x_bounds(handle: CacheHandle) -> tuple[np.ndarray, np.ndarray]:
    """Level 0's (x_min, x_max) per chunk, read once per handle.

    One float pair per chunk_size samples, so a few hundred KB for the
    largest series; cheap to keep and consulted on every pan and zoom.
    """
    bounds = handle._memo.get("level0_x_bounds")
    if bounds is None:
        group = handle.level_group(0)
        bounds = (np.asarray(group["x_min"]), np.asarray(group["x_max"]))
        handle._memo["level0_x_bounds"] = bounds
    return bounds
