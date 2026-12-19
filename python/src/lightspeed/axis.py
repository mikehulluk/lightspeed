"""Where a seriessource table's x column puts each row on the x axis
(doc/seriessource.md, section 13.2).

A part's rows have **coordinates**, what its pyramid is built over: none
when its x is a range of moments or numbers, or there is no x (row `i` is
at `i`); the stored x values (date-times as int64 nanoseconds); or for a
calendar the day (since 1970) its `renderAnchor` names. The axis places a
coordinate `c` at `x0 + c * dx`, and a calendar with a `timeZone` at the
UTC moment that day begins there. `axis_x` does both, as plots place rows.
"""

from __future__ import annotations

import datetime
import functools
from fractions import Fraction
from typing import Any

import numpy as np
import seriessource as ss
from seriessource.ranges import SECONDS, parse_period

_EPOCH = datetime.datetime(1970, 1, 1)
_EPOCH_ORDINAL = _EPOCH.toordinal()
_MONTHS = {"month": 1, "quarter": 3, "year": 12}
_CALENDARS = ("date", "calendarPeriod")
_DAY = Fraction(86400)


def axis_kind(table: ss.Table) -> str:
    """The kind of x axis a table draws on, from its x column: `utc` (days
    since 1970, UTC, as matplotlib's dates) for datetimes and for calendar
    periods with a time zone, `dates` (days, no time zone) for calendar
    periods without one, `elapsed <unit>` for numbers in a time unit, and
    `number` for other numbers and for a table with no x (row numbers). Two
    series share an axis only if their kinds are equal."""
    column = table.x_column
    if column is None:
        return "number"
    if column.dtype == "datetime":
        return "utc"
    if column.dtype in _CALENDARS:
        return "utc" if column.time_zone is not None else "dates"
    return f"elapsed {column.unit}" if column.unit in SECONDS else "number"


def axis_x(part: ss.PartReader, start: int = 0, stop: int | None = None) -> np.ndarray:
    """The x of a part's rows `start` to `stop` (default its last), as
    float64, exactly where plots put them."""
    stop = part.row_count if stop is None else stop
    x0, dx, zone = placement(part)
    if stored_dtype(part) is None:  # placed by row
        return place(np.arange(start, stop, dtype=np.float64), x0, dx, zone)
    return place(stored_x(part.table, part.x, start, stop), x0, dx, zone)


# --- the pyramid's coordinates ------------------------------------------------------


def x_from(table: ss.Table, number: int) -> dict[str, Any] | None:
    """What shapes the coordinates a part's pyramid stores, for its key: None
    when it stores none (no x, or a range of moments or numbers)."""
    column = table.x_column
    if column is None:
        return None
    is_range = isinstance(table.parts[number].arrays[table.x], ss.Range)
    if column.dtype in _CALENDARS:
        anchor = column.render_anchor or "periodStart"
        obj: dict[str, Any] = {"from": "calendar", "renderAnchor": anchor}
        if column.dtype == "date" and anchor != "periodStart" and not is_range:
            obj["unit"] = column.unit or "day"  # the period each date starts, so where it ends
        return obj
    if is_range:
        return None
    return {"from": "ns" if column.dtype == "datetime" else "values"}


def stored_dtype(part: ss.PartReader) -> np.dtype | None:
    """The type a part's pyramid stores its coordinates as; None for none."""
    column = part.table.x_column
    if column is None:
        return None
    if column.dtype in _CALENDARS or column.dtype == "datetime":
        if isinstance(part.x, ss.RangeSource) and column.dtype == "datetime":
            return None
        return np.dtype(np.int64)
    return None if isinstance(part.x, ss.RangeSource) else np.dtype(part.x.dtype)


def stored_x(table: ss.Table, x: Any, start: int, stop: int) -> np.ndarray:
    """The coordinates of rows `start` to `stop` of a part whose x source
    (its `PartReader.x`) is `x`."""
    column = table.x_column
    anchor = column.render_anchor
    if isinstance(x, ss.RangeSource):  # a calendar range: periods, worked out
        first = parse_period(x.start, "a period")
        ordinals = first.ordinal + np.arange(start, stop, dtype=np.int64) * x.step
        return _anchored(*_period_days(first.kind, ordinals), anchor)
    values = x.read_range(start, stop)
    if column.dtype == "calendarPeriod":
        kind, ordinals = _parse_periods(values)
        return _anchored(*_period_days(kind, ordinals), anchor)
    if column.dtype == "date":
        days = np.asarray(values).astype("datetime64[D]").view(np.int64)
        return _anchored(days, _after(days, column.unit or "day"), anchor)
    if column.dtype == "datetime":
        return np.asarray(values).astype("datetime64[ns]").view(np.int64)
    return np.asarray(values)


# --- placing coordinates ------------------------------------------------------------


def placement(part: ss.PartReader) -> tuple[float, float, str | None]:
    """(x0, dx, zone) placing a part's coordinates (or, storing none, its
    rows) on its axis: each part exactly at its own range's start and step."""
    column, x = part.table.x_column, part.x
    if column is None:
        return float(part.positions[0]), 1.0, None
    if column.dtype in _CALENDARS:
        return 0.0, 1.0, column.time_zone
    if isinstance(x, ss.RangeSource):
        scale = _DAY if column.dtype == "datetime" else 1
        return float(x.start / scale), float(x.step / scale), None
    if column.dtype == "datetime":  # int64 nanoseconds since 1970
        return 0.0, 1 / 86_400e9, None
    return 0.0, 1.0, None


def place(coordinates: np.ndarray, x0: float, dx: float, zone: str | None) -> np.ndarray:
    x = x0 + np.asarray(coordinates, dtype=np.float64) * dx
    return local_days_to_utc(x, zone) if zone is not None else x


def gap_over(table: ss.Table) -> float | None:
    """A table's `gapOver` in its axis' units (days for datetimes and
    calendars); else None."""
    gap = table.gap()
    if gap is None:
        return None
    return float(gap / _DAY) if table.x_column.dtype == "datetime" else float(gap)


# --- calendars, vectorised ----------------------------------------------------------


def _anchored(start: np.ndarray, end: np.ndarray, anchor: str | None) -> np.ndarray:
    """The day of each period its readings are drawn at: its first day, the
    day after it, or the middle, rounded down."""
    if anchor in (None, "periodStart"):
        return start
    return end if anchor == "periodEnd" else (start + end) // 2


def _start_days(kind: str, ordinals: np.ndarray) -> np.ndarray:
    """Days since 1970 of the first day of periods given by seriessource's
    ordinals (days and weeks from 0001-01-01, months from year 0, and so on)."""
    if kind == "day":
        return ordinals - _EPOCH_ORDINAL
    if kind == "week":
        return ordinals * 7 + 1 - _EPOCH_ORDINAL
    months = ordinals * _MONTHS[kind] - 1970 * 12
    return months.astype("datetime64[M]").astype("datetime64[D]").view(np.int64)


def _period_days(kind: str, ordinals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _start_days(kind, ordinals), _start_days(kind, ordinals + 1)


def _after(days: np.ndarray, unit: str) -> np.ndarray:
    """The first day after periods of kind `unit` starting on `days`."""
    if unit in ("day", "week"):
        return days + (1 if unit == "day" else 7)
    return (days.astype("datetime64[D]").astype("datetime64[M]") + _MONTHS[unit]).astype(
        "datetime64[D]").view(np.int64)


def _parse_periods(values: np.ndarray) -> tuple[str, np.ndarray]:
    """calendarPeriod text (one kind, as seriessource reads it) as (kind,
    ordinals), without a loop over rows."""
    if not len(values):
        return "day", np.array([], dtype=np.int64)
    kind = parse_period(str(values[0]), "a period").kind
    text = np.asarray(values, dtype="U10")
    if kind in ("day", "month", "year"):
        unit = {"day": "D", "month": "M", "year": "Y"}[kind]
        numbers = text.astype(f"datetime64[{unit}]").view(np.int64)
        if kind == "day":
            return kind, numbers + _EPOCH_ORDINAL
        return kind, numbers + 1970 * (12 if kind == "month" else 1)
    years = text.astype("U4").astype(np.int64)
    chars = text.view("U1").reshape(len(text), 10)
    if kind == "quarter":  # 2024-Q1
        return kind, years * 4 + chars[:, 6].astype(np.int64) - 1
    # 2024-W03: weeks from the Monday of ISO week 1, the week holding 4 January.
    weeks = chars[:, 6].astype(np.int64) * 10 + chars[:, 7].astype(np.int64)
    january_4 = (years - 1970).astype("datetime64[Y]").astype("datetime64[D]").view(np.int64) + 3
    monday = january_4 - (january_4 + 3) % 7  # 1970-01-01 was a Thursday
    return kind, (monday + (weeks - 1) * 7 + _EPOCH_ORDINAL - 1) // 7


# --- time zones ---------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _zone(name: str) -> Any:
    import zoneinfo

    return zoneinfo.ZoneInfo(name)


def _offset_at_midnight(day: int, zone: Any) -> float:
    """The zone's UTC offset at the start of a local date, in days."""
    moment = (_EPOCH + datetime.timedelta(days=day)).replace(tzinfo=zone)
    return moment.utcoffset().total_seconds() / 86400.0


def local_days_to_utc(days: np.ndarray, zone: str) -> np.ndarray:
    """Local dates (days since 1970) as the UTC moments their days begin, in
    days. The offset changes a few times a year: it is looked up once a
    week across the dates' span, and each change found exactly by bisection,
    never once per row."""
    days = np.asarray(days, dtype=np.float64)
    out = days.copy()
    finite = np.isfinite(days)
    if not finite.any():
        return out
    whole = np.floor(days[finite]).astype(np.int64)
    tz = _zone(zone)
    unique = np.unique(whole)
    weekly = np.arange(unique[0], unique[-1] + 7, 7)
    samples = unique if len(unique) <= len(weekly) else weekly
    found = [_offset_at_midnight(int(day), tz) for day in samples]
    starts, offsets = [int(samples[0])], [found[0]]
    for before, after, offset in zip(samples[:-1], samples[1:], found[1:]):
        if offset == offsets[-1]:
            continue
        a, b = int(before), int(after)  # the change is after day a, at or before day b
        while b - a > 1:
            middle = (a + b) // 2
            if _offset_at_midnight(middle, tz) == offsets[-1]:
                a = middle
            else:
                b = middle
        starts.append(b)
        offsets.append(_offset_at_midnight(b, tz))
    out[finite] = days[finite] - np.asarray(offsets)[np.searchsorted(starts, whole, side="right") - 1]
    return out


def utc_to_local_days(x: float, zone: str) -> float:
    """The inverse, for one moment: a UTC moment in days as a local date in days."""
    try:
        moment = datetime.datetime.fromtimestamp(x * 86400.0, tz=_zone(zone))
    except (OverflowError, OSError, ValueError):
        return x
    return x + moment.utcoffset().total_seconds() / 86400.0
