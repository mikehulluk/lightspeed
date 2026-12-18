"""Where a seriessource index puts each row on the x axis (doc/seriessource.md, section 13.2).

A part's rows have **coordinates**, what its pyramid is built over: none for
a regular index (row `i` is at `i`), the index column's values (date-times
as int64 nanoseconds), or for a calendar the day (since 1970) its
`renderAnchor` names. The axis places a coordinate `c` at `x0 + c * dx`,
and a calendar with a `timeZone` at the UTC moment that day begins there.
`axis_x` does both, as plots place rows.
"""

from __future__ import annotations

import datetime
import functools
from fractions import Fraction
from typing import Any

import numpy as np
import seriessource as ss
from seriessource.timeindex import SECONDS, parse_calendar_step, parse_duration, parse_period, parse_start

_EPOCH = datetime.datetime(1970, 1, 1)
_EPOCH_ORDINAL = _EPOCH.toordinal()
_MONTHS = {"month": 1, "quarter": 3, "year": 12}


def axis_kind(index: Any) -> str:
    """The kind of x axis a seriessource index draws on: `utc` (days since
    1970, UTC, as matplotlib's dates), `elapsed <unit>` (numbers in the
    start's unit), `dates` (days, no time zone) or `number`. Two series
    share an axis only if their kinds are equal."""
    if isinstance(index, ss.RegularTime) or (isinstance(index, ss.IrregularTime) and index.unit is not None):
        unit = _clock_or_unit(index)
        return "utc" if unit is None else f"elapsed {unit}"
    if isinstance(index, ss.IrregularTime):
        return "utc"
    if isinstance(index, (ss.RegularCalendar, ss.IrregularCalendar)):
        return "utc" if index.time_zone is not None else "dates"
    return "number"


def axis_x(index: Any, part_index: ss.PartIndex, count: int, column: np.ndarray | None = None) -> np.ndarray:
    """The x of a part's `count` rows, as float64, exactly where plots put
    them: `part_index` is the `PartReader`'s `index`, and `column` the
    index column's values for an index with a column (for `irregularArray`
    they are the x)."""
    if (column is None) != (index.column is None):
        raise ValueError(f"a {index.kind} index takes {'its column' if index.column else 'no column'}")
    if column is not None and len(column) != count:
        raise ValueError(f"{count} rows were given {len(column)} index values")
    x0, dx, zone = placement(index, part_index)
    if index.column is None and not isinstance(index, ss.RegularCalendar):
        coordinates = np.arange(count, dtype=np.float64)
    else:
        coordinates = stored_x(index, part_index, 0, count, column)
    return place(coordinates, x0, dx, zone)


# --- the pyramid's coordinates ------------------------------------------------------


def x_from(index: Any) -> dict[str, Any] | None:
    """What shapes the coordinates a pyramid stores, for its key: None for a
    regular index (it stores none)."""
    if isinstance(index, ss.IrregularTime):
        return {"from": "ns" if index.unit is None else "values"}
    if isinstance(index, ss.IrregularArray):
        return {"from": "values"}
    if isinstance(index, (ss.RegularCalendar, ss.IrregularCalendar)):
        anchor = index.render_anchor or "periodStart"
        obj: dict[str, Any] = {"from": "calendar", "renderAnchor": anchor}
        if isinstance(index, ss.RegularCalendar):
            obj["step"] = parse_calendar_step(index.step, "step")[0]
        elif anchor != "periodStart" and index.unit is not None:
            obj["unit"] = index.unit  # the period each date starts, so where it ends
        return obj
    return None


def stored_dtype(index: Any, column_dtype: np.dtype | None) -> np.dtype | None:
    """The type a pyramid's coordinates are stored as; None for none."""
    if isinstance(index, (ss.RegularCalendar, ss.IrregularCalendar)) or (
            isinstance(index, ss.IrregularTime) and index.unit is None):
        return np.dtype(np.int64)
    return None if index.column is None else np.dtype(column_dtype)


def stored_x(index: Any, part_index: ss.PartIndex, start: int, stop: int, column: np.ndarray | None) -> np.ndarray:
    """The coordinates of rows `start` to `stop`; `column` is the index
    column's values of those rows."""
    if isinstance(index, ss.RegularCalendar):
        first = parse_period(part_index.first, "a period")
        ordinals = first.ordinal + np.arange(start, stop, dtype=np.int64) * part_index.step
        return _anchored(*_period_days(first.kind, ordinals), index.render_anchor)
    if isinstance(index, ss.IrregularCalendar):
        if index.unit is None:  # calendarPeriod text
            kind, ordinals = _parse_periods(column)
            return _anchored(*_period_days(kind, ordinals), index.render_anchor)
        days = np.asarray(column).astype("datetime64[D]").view(np.int64)
        return _anchored(days, _after(days, index.unit), index.render_anchor)
    if isinstance(index, ss.IrregularTime) and index.unit is None:
        return np.asarray(column).astype("datetime64[ns]").view(np.int64)
    return np.asarray(column)


# --- placing coordinates ------------------------------------------------------------


def placement(index: Any, part_index: ss.PartIndex) -> tuple[float, float, str | None]:
    """(x0, dx, zone) placing a part's coordinates on its axis."""
    if isinstance(index, ss.RegularTime):
        scale = _seconds_per_unit(index)
        return float(part_index.first / scale), float(part_index.step / scale), None
    if isinstance(index, ss.IrregularTime):
        if index.unit is None:  # int64 nanoseconds since 1970
            return 0.0, 1 / 86_400e9, None
        scale = _seconds_per_unit(index)
        return float(part_index.start / scale), float(SECONDS[index.unit] / scale), None
    if isinstance(index, (ss.RegularInt, ss.RegularFloat)):
        return float(part_index.first), float(part_index.step), None
    if isinstance(index, ss.NoIndex):
        return float(part_index.first), 1.0, None
    if isinstance(index, (ss.RegularCalendar, ss.IrregularCalendar)):
        return 0.0, 1.0, index.time_zone
    return 0.0, 1.0, None  # irregularArray: the values


def place(coordinates: np.ndarray, x0: float, dx: float, zone: str | None) -> np.ndarray:
    x = x0 + np.asarray(coordinates, dtype=np.float64) * dx
    return local_days_to_utc(x, zone) if zone is not None else x


def gap_over(index: Any) -> float | None:
    """An irregularTime index's `gapOver` in its axis' units; else None."""
    if not isinstance(index, ss.IrregularTime) or index.gap_over is None:
        return None
    scale = Fraction(86400) if index.unit is None else _seconds_per_unit(index)
    return float(parse_duration(index.gap_over, "gapOver") / scale)


def _clock_or_unit(index: Any) -> str | None:
    """None for a moment start; the unit of an elapsed one ("0 us" is "us")."""
    start = index.start or "0 s"
    return None if parse_start(start, "start").clock else start.split(" ")[1]


def _seconds_per_unit(index: Any) -> Fraction:
    """Seconds in one unit of a time index's axis: a day on a clock."""
    unit = _clock_or_unit(index)
    return Fraction(86400) if unit is None else SECONDS[unit]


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
