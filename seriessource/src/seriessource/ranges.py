"""Exact numbers, moments, durations and calendar periods, and `Range`, an
x column's array with nothing stored (doc/seriessource.md, sections 7.2 and
7.5).

Every time is an exact `Fraction`: of a second since 1970-01-01T00:00:00Z
for a moment, of a column's unit for a number. A calendar period is a kind
and an ordinal, so stepping by periods is integer arithmetic.
"""

from __future__ import annotations

import datetime as _dt
import decimal as _decimal
import math
import re
from dataclasses import KW_ONLY, dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from .arrays import _plain_int
from .jsontext import _expect_object, _optional
from .errors import SpecError

# --- numbers ----------------------------------------------------------------

_NUMBER = re.compile(r"^(-?)(\d+)(?:\.(\d+))?$|^(-?)(\d+)/(\d+)$")


def parse_number(text: Any, what: str) -> Fraction:
    """A whole number, a decimal or a fraction, exactly: "5", "0.001", "1/3"."""
    if not isinstance(text, str):
        raise SpecError(f"{what} is written as text, such as \"0.001\" or \"1/3\", not {text!r}")
    match = _NUMBER.match(text)
    if not match:
        raise SpecError(f"{what} is a whole number, a decimal or a fraction (\"5\", \"0.001\", \"1/3\"), "
                        f"not {text!r}")
    if match.group(2) is not None:
        sign, whole, decimals = match.group(1), match.group(2), match.group(3) or ""
        value = Fraction(int(whole + decimals), 10 ** len(decimals))
    else:
        sign, top, bottom = match.group(4), int(match.group(5)), int(match.group(6))
        if bottom == 0:
            raise SpecError(f"{what}: {text!r} divides by 0")
        value = Fraction(top, bottom)
    return -value if sign else value


def exact(value: Fraction | int) -> str:
    """The one written form of an exact number (section 7.5): "p/q", "/q"
    left out when q is 1, a minus sign in front if negative."""
    value = Fraction(value)
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


# --- durations and moments --------------------------------------------------

# The time units: a duration's, a number x column's that makes its axis
# elapsed time, and a stored datetime array's (`unit`, with `origin`).
SECONDS = {"ns": Fraction(1, 10**9), "us": Fraction(1, 10**6), "ms": Fraction(1, 1000), "s": Fraction(1),
           "min": Fraction(60), "h": Fraction(3600), "day": Fraction(86400)}


def parse_duration(text: Any, what: str) -> Fraction:
    """A number and a unit (`ns`, `us`, `ms`, `s`, `min`, `h`, `day`), in seconds."""
    if not isinstance(text, str) or text.count(" ") != 1:
        raise SpecError(f"{what} is a number and a unit, such as \"1 ms\" or \"1/3 s\", not {text!r}")
    number, unit = text.split(" ")
    if unit not in SECONDS:
        raise SpecError(f"{what}: the unit of {text!r} is one of {', '.join(SECONDS)}")
    return parse_number(number, what) * SECONDS[unit]


_MOMENT = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,9}))?Z$")
_EPOCH = _dt.date(1970, 1, 1).toordinal()


def parse_moment(text: str, what: str) -> Fraction:
    """ISO 8601 in UTC, ending Z, to the nanosecond: seconds since 1970."""
    match = _MOMENT.match(text)
    if not match:
        raise SpecError(f"{what} is a moment, such as \"2026-12-18T09:00:00Z\" (UTC, ending Z), not {text!r}")
    year, month, day, hour, minute, second = (int(match.group(i)) for i in range(1, 7))
    try:
        days = _dt.date(year, month, day).toordinal() - _EPOCH
        _dt.time(hour, minute, second)
    except ValueError:
        raise SpecError(f"{what}: {text!r} is not a moment that exists") from None
    fraction = match.group(7) or ""
    return (days * 86400 + hour * 3600 + minute * 60 + second) + Fraction(int(fraction or 0), 10 ** len(fraction))


# --- Python and numpy values, as the text a spec holds ------------------------
#
# A range's start and step, a gapOver and an origin are text
# ("2026-12-18T09:00:00Z", "1 ms", "0.25", "2024-01").
# Constructors also take the Python and numpy values that say the same thing
# exactly, and write them as that text, so the JSON form is unchanged.

_NUMPY_UNITS = {"W": Fraction(604800), "D": Fraction(86400), "h": Fraction(3600), "m": Fraction(60),
                "s": Fraction(1), "ms": Fraction(1, 10**3), "us": Fraction(1, 10**6), "ns": Fraction(1, 10**9),
                "ps": Fraction(1, 10**12), "fs": Fraction(1, 10**15), "as": Fraction(1, 10**18)}
_UTC_EPOCH = _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc)


def _numpy_seconds(value: Any, what: str) -> Fraction:
    """A numpy datetime64 (seconds since 1970, taken as UTC) or timedelta64
    (seconds), exactly."""
    if np.isnat(value):
        raise SpecError(f"{what} is NaT, which is no time")
    unit, multiple = np.datetime_data(value.dtype)
    if unit in ("Y", "M"):
        if isinstance(value, np.timedelta64):
            raise SpecError(f"{what}: {value!r} is in years or months, which are not a fixed length")
        value = value.astype("datetime64[D]")
        unit, multiple = "D", 1
    if unit not in _NUMPY_UNITS:
        raise SpecError(f"{what}: {value!r} has no unit")
    return int(value.astype(np.int64)) * multiple * _NUMPY_UNITS[unit]


def _moment_seconds(value: Any, what: str) -> Fraction | None:
    """An aware datetime or a datetime64 (UTC) as seconds since 1970; None
    for anything else. A naive datetime raises."""
    if isinstance(value, _dt.datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise SpecError(f"{what}: {value!r} has no time zone, so it is not a moment: give it a tz, such as "
                            "datetime.timezone.utc")
        delta = value - _UTC_EPOCH
        return Fraction(delta.days * 86400 + delta.seconds) + Fraction(delta.microseconds, 10**6)
    if isinstance(value, np.datetime64):
        return _numpy_seconds(value, what)
    return None


def _duration_seconds(value: Any, what: str) -> Fraction | None:
    """A timedelta or timedelta64 as seconds; None for anything else."""
    if isinstance(value, _dt.timedelta):
        return Fraction(value.days * 86400 + value.seconds) + Fraction(value.microseconds, 10**6)
    if isinstance(value, np.timedelta64):
        return _numpy_seconds(value, what)
    return None


def moment_text(seconds: Fraction, what: str) -> str:
    """Seconds since 1970 as a moment's text: UTC, ending Z, the fraction
    of a second to the nanosecond with no trailing zeros."""
    days, rest = divmod(Fraction(seconds), 86400)
    try:
        day = _dt.date.fromordinal(_EPOCH + int(days))
    except (ValueError, OverflowError):
        raise SpecError(f"{what}: the moment is outside the years 1 to 9999") from None
    whole = int(rest)
    nanoseconds = (rest - whole) * 10**9
    if nanoseconds.denominator != 1:
        raise SpecError(f"{what}: the moment is not a whole number of nanoseconds")
    text = f"{day.isoformat()}T{whole // 3600:02d}:{whole // 60 % 60:02d}:{whole % 60:02d}"
    if nanoseconds:
        text += f".{int(nanoseconds):09d}".rstrip("0")
    return text + "Z"


def duration_text(seconds: Fraction) -> str:
    """Seconds as a duration's text: a whole number of the largest unit that
    holds it exactly ("90 s", "2 h", "250 us"), else a fraction of a second
    ("1/3 s")."""
    seconds = Fraction(seconds)
    if seconds == 0:
        return "0 s"
    for unit in ("h", "min", "s", "ms", "us", "ns"):
        count = seconds / SECONDS[unit]
        if count.denominator == 1:
            return f"{count.numerator} {unit}"
    return f"{exact(seconds)} s"


def number_text(value: Any, what: str) -> Any:
    """A number as the text a range holds: an int as it is; a float
    as the shortest decimal that reads back as it (repr: float(text) ==
    value; for a numpy float32, its own shortest, "0.1"); a
    Fraction or Decimal exactly, as a decimal if it has a finite one, else
    "p/q". Text, and anything else, as it was (checked when parsed)."""
    if isinstance(value, (bool, np.bool_)) or isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            raise SpecError(f"{what} is a finite number, not {value!r}")
        return _decimal_text(_decimal.Decimal(np.format_float_positional(value, unique=True, trim="-")))
    if isinstance(value, _decimal.Decimal):
        if not value.is_finite():
            raise SpecError(f"{what} is a finite number, not {value!r}")
        return _decimal_text(value)
    if isinstance(value, Fraction):
        denominator = value.denominator
        twos = fives = 0
        while denominator % 2 == 0:
            denominator //= 2
            twos += 1
        while denominator % 5 == 0:
            denominator //= 5
            fives += 1
        if denominator != 1:
            return exact(value)
        places = max(twos, fives)
        return _decimal_text(_decimal.Decimal(value.numerator * 10**places // value.denominator).scaleb(-places))
    return value


def _decimal_text(value: _decimal.Decimal) -> str:
    """A finite Decimal as plain digits: no exponent, no trailing zeros
    after the point, no "-0"."""
    if value == 0:
        return "0"
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def duration_value_text(value: Any, what: str) -> Any:
    """A duration's text: a timedelta or timedelta64.
    Text, and anything else, as it was."""
    if isinstance(value, (_dt.datetime, np.datetime64)):
        raise SpecError(f"{what} is a duration, such as \"1 ms\" or a timedelta, not a moment ({value!r})")
    seconds = _duration_seconds(value, what)
    if seconds is not None:
        return duration_text(seconds)
    if isinstance(value, (int, float, Fraction, _decimal.Decimal, np.number)) and not isinstance(value, bool):
        raise SpecError(f"{what} is a duration with its unit, such as \"1 ms\" or a timedelta, not the bare "
                        f"number {value!r}")
    return value


def period_text(value: Any, kind: str | None, what: str) -> Any:
    """A calendar start as a period's text: a `date` (or a datetime64 of a
    whole day) as the period of `kind` it is the first day of, else
    SpecError. Text, and anything else, as it was."""
    if isinstance(value, np.datetime64) and not np.isnat(value):
        day = value.astype("datetime64[D]")
        if day != value:
            raise SpecError(f"{what} is a day, and {value!r} has a time of day")
        value = _dt.date.fromordinal(_EPOCH + int(day.astype(np.int64)))
    if isinstance(value, _dt.datetime):
        raise SpecError(f"{what} is a calendar period or a date, not a datetime ({value!r}): give a date")
    if not isinstance(value, _dt.date):
        return value
    kind = kind or "day"
    texts = {"day": value.isoformat(), "week": "{0:04d}-W{1:02d}".format(*value.isocalendar()[:2]),
             "month": f"{value.year:04d}-{value.month:02d}",
             "quarter": f"{value.year:04d}-Q{(value.month - 1) // 3 + 1}", "year": f"{value.year:04d}"}
    text = texts[kind]
    if parse_period(text, what).first_day() != value:
        raise SpecError(f"{what}: {value} is not the first day of a {kind}, so it names no {kind}")
    return text


# --- calendar periods -------------------------------------------------------

PERIODS = ("day", "week", "month", "quarter", "year")
_PERIOD_FORMS = (("day", re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")), ("week", re.compile(r"^(\d{4})-W(\d{2})$")),
                 ("month", re.compile(r"^(\d{4})-(\d{2})$")), ("quarter", re.compile(r"^(\d{4})-Q(\d)$")),
                 ("year", re.compile(r"^(\d{4})$")))


@dataclass(frozen=True, order=True)
class Period:
    """A calendar period: its kind ("day", "week", "month", "quarter",
    "year") and its `ordinal`, its number among periods of that kind (days
    and weeks from 0001-01-01, months from year 0, and so on); `str()` is its
    text ("2024-03", "2024-W10"), `first_day()` its first day."""

    kind: str
    ordinal: int

    def __add__(self, count: int) -> "Period":
        return Period(self.kind, self.ordinal + count)

    def first_day(self) -> _dt.date:
        kind, n = self.kind, self.ordinal
        if kind == "day":
            return _dt.date.fromordinal(n)
        if kind == "week":
            return _dt.date.fromordinal(n * 7 + 1)
        if kind == "month":
            return _dt.date(n // 12, n % 12 + 1, 1)
        if kind == "quarter":
            return _dt.date(n // 4, n % 4 * 3 + 1, 1)
        return _dt.date(n, 1, 1)

    def __str__(self) -> str:
        day = self.first_day()
        if self.kind == "day":
            return day.isoformat()
        if self.kind == "week":
            year, week, _ = day.isocalendar()
            return f"{year:04d}-W{week:02d}"
        if self.kind == "month":
            return f"{day.year:04d}-{day.month:02d}"
        if self.kind == "quarter":
            return f"{day.year:04d}-Q{(day.month - 1) // 3 + 1}"
        return f"{day.year:04d}"


def parse_period(text: Any, what: str) -> Period:
    """`2024-01-15` (day), `2024-W03`, `2024-01`, `2024-Q1`, `2024`."""
    if isinstance(text, str):
        for kind, form in _PERIOD_FORMS:
            match = form.match(text)
            if not match:
                continue
            numbers = [int(g) for g in match.groups()]
            try:
                if kind == "day":
                    return Period(kind, _dt.date(*numbers).toordinal())
                if kind == "week":
                    return Period(kind, (_dt.date.fromisocalendar(numbers[0], numbers[1], 1).toordinal() - 1) // 7)
                if kind == "month" and 1 <= numbers[1] <= 12 and numbers[0] >= 1:
                    return Period(kind, numbers[0] * 12 + numbers[1] - 1)
                if kind == "quarter" and 1 <= numbers[1] <= 4 and numbers[0] >= 1:
                    return Period(kind, numbers[0] * 4 + numbers[1] - 1)
                if kind == "year" and numbers[0] >= 1:
                    return Period(kind, numbers[0])
            except ValueError:
                pass
            break
    raise SpecError(f"{what} is a calendar period that exists (\"2024-01-15\", \"2024-W03\", \"2024-01\", "
                    f"\"2024-Q1\", \"2024\"), not {text!r}")


def parse_calendar_step(text: Any, what: str) -> tuple[int, str]:
    """"3 month": a count from 1 and a period kind (plurals allowed)."""
    match = re.match(r"^(\d+) (day|week|month|quarter|year)s?$", text) if isinstance(text, str) else None
    if not match or int(match.group(1)) == 0:
        raise SpecError(f"{what} is a whole number of periods from 1, such as \"1 month\" or \"7 day\", not {text!r}")
    return int(match.group(1)), match.group(2)


def _time_zone(name: Any, what: str) -> None:
    if name is None:
        return
    import zoneinfo

    if not isinstance(name, str):
        raise SpecError(f"{what} is an IANA time zone name, such as \"Europe/London\"")
    try:
        zoneinfo.ZoneInfo(name)
    except (zoneinfo.ZoneInfoNotFoundError, ValueError):
        raise SpecError(f"{what}: no time zone is called {name!r}") from None


_ANCHORS = ("periodStart", "periodMidpoint", "periodEnd")


def _anchor(value: Any, what: str) -> None:
    if value is not None and value not in _ANCHORS:
        raise SpecError(f"{what}'s renderAnchor is one of {', '.join(_ANCHORS)}, not {value!r}")


_ANCHORS_TEXT = ", ".join(_ANCHORS)


def moment_value_text(value: Any, what: str) -> Any:
    """A moment as its text: an aware datetime or a datetime64 (UTC). Text,
    and anything else, as it was (checked when parsed)."""
    seconds = _moment_seconds(value, what)
    return value if seconds is None else moment_text(seconds, what)


def canonical_moment(text: Any, what: str) -> str:
    """A moment's one written form: "2026-12-18T09:00:00.000Z" is
    "2026-12-18T09:00:00Z"."""
    return moment_text(parse_moment(moment_value_text(text, what), what), what)


# --- the x column's types (section 7.2) -----------------------------------------

NUMBER_TYPES = ("double", "integer", "natural")
CALENDAR_TYPES = ("date", "calendarPeriod")
X_TYPES = ("datetime", *CALENDAR_TYPES, *NUMBER_TYPES)


def period_kind(column: Any) -> str | None:
    """The kind of period a date column's dates begin (its `unit`, default
    day); None for other columns (a calendarPeriod's kind is its values')."""
    return (column.unit or "day") if column.dtype == "date" else None


# --- ranges ---------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class Range:
    """An x column's array with nothing stored: row n of the part is
    `start + (start_row + n) × step`, exactly (section 7.2). Its column's
    type says what `start` and `step` are: a moment and a duration
    (`datetime`), a period and a count of periods (`date`, `calendarPeriod`),
    or numbers in the column's unit. Python values are written as that text:
    a datetime as a moment, a timedelta as a duration, a date as a period, a
    number exactly."""

    start: Any
    step: Any
    _: KW_ONLY
    start_row: int = 0
    kind = "range"

    def __post_init__(self) -> None:
        step = self.step
        if isinstance(step, (_dt.timedelta, np.timedelta64)):
            step = duration_value_text(step, "a range's step")
        elif isinstance(step, (_dt.datetime, _dt.date, np.datetime64)):
            raise SpecError(f"a range's step is a duration, a count of periods or a number, not {step!r}")
        else:
            step = number_text(step, "a range's step")
        if not isinstance(step, str):
            raise SpecError(f"a range's step is text (\"1 ms\", \"1 day\", \"0.5\") or a timedelta or number, not "
                            f"{self.step!r}")
        start = self.start
        if isinstance(start, (_dt.timedelta, np.timedelta64)):
            raise SpecError(f"a range's start is a moment, a period or a number, not the duration {start!r}")
        if isinstance(start, (_dt.datetime, np.datetime64)) and not (
                isinstance(start, np.datetime64) and np.datetime_data(start.dtype)[0] in ("D", "M", "Y", "W")):
            start = moment_value_text(start, "a range's start")
        elif isinstance(start, (_dt.date, np.datetime64)):
            kind = None
            match = re.match(r"^\d+ (day|week|month|quarter|year)s?$", step)
            if match:
                kind = match.group(1)
            start = period_text(start, kind, "a range's start")
        else:
            start = number_text(start, "a range's start")
        if not isinstance(start, str):
            raise SpecError(f"a range's start is text (\"2026-12-18T09:00:00Z\", \"2024-01\", \"0\") or a datetime, "
                            f"date or number, not {self.start!r}")
        if not _plain_int(self.start_row) or self.start_row < 0:
            raise SpecError(f"a range's startRow is a whole number from 0, not {self.start_row!r}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "step", step)
        object.__setattr__(self, "start_row", int(self.start_row))

    def __repr__(self) -> str:
        extra = f", start_row={self.start_row}" if self.start_row else ""
        return f"Range(start={self.start!r}, step={self.step!r}{extra})"

    def to_json(self, *, base: Any = None, self_path: Any = None) -> dict[str, Any]:
        obj: dict[str, Any] = {"kind": "range", "start": self.start, "step": self.step}
        if self.start_row:
            obj["startRow"] = self.start_row
        return obj

    @classmethod
    def from_json(cls, obj: Any) -> "Range":
        _expect_object(obj, "a range", {"kind", "start", "step", "startRow"})
        for key in ("start", "step"):
            if not isinstance(obj.get(key), str):
                raise SpecError(f"a range's {key} is text, such as \"2026-12-18T09:00:00Z\", \"1 ms\" or \"0.5\"")
        return cls(obj["start"], obj["step"], start_row=_optional(obj, "startRow", int, "a range") or 0)


@dataclass(frozen=True)
class RangeX:
    """A range resolved for its column: `first`, the exact place of the
    part's row 0, and `step`. `kind` "moment" (Fractions of a second since
    1970), "number" (Fractions in the column's unit) or "period" (`first` a
    Period, `step` a count of periods); `dtype` the column's type."""

    kind: str
    first: Any
    step: Any
    dtype: str

    def at(self, row: int) -> Any:
        """The exact place of row `row` of the part."""
        return self.first + row * self.step

    def key(self, row: int) -> Any:
        """Row `row`'s place as order and gaps compare it (`exact_key`)."""
        place = self.at(row)
        return (place.kind, place.first_day().toordinal()) if self.kind == "period" else place

    def _identity_json(self, count: int) -> dict[str, Any]:
        """What an array of `count` rows of it holds (section 7.5): equal
        ranges have one identity, however they were written."""
        if self.kind == "moment":
            first, step = {"moment": exact(self.first)}, {"seconds": exact(self.step)}
        elif self.kind == "number":
            first, step = {"value": exact(self.first)}, exact(self.step)
        else:
            first, step = {"period": str(self.first)}, f"{self.step} {self.first.kind}"
        return {"kind": "range", "first": first, "step": step, "rows": count, "readAs": {"dtype": self.dtype}}

    def values(self, start: int, stop: int) -> np.ndarray:
        """Rows `start` to `stop` as the column's type gives them:
        datetime64[ns] (exact when a whole number of nanoseconds, else the
        nearest, half up), float64 (the float nearest the exact value),
        int64 (exactly), datetime64[D] (each period's first day) or period
        text. Past what the type holds raises `ss.Error`."""
        from .errors import Error

        rows = np.arange(start, stop, dtype=np.int64)
        if self.kind == "period":
            if self.dtype == "date":
                return period_first_days(self.first.kind, self.first.ordinal + rows * self.step).astype(
                    "datetime64[D]")
            return periods_text(self.first, self.step, rows)
        if self.kind == "moment":
            numbers, denominator = numerators(self.first * 10**9, self.step * 10**9, start, stop)
            nanoseconds = round_div(numbers, denominator)
            if nanoseconds.dtype != np.int64:
                raise Error("a range's times pass what datetime64[ns] holds (the years 1678 to 2262)")
            return nanoseconds.view("datetime64[ns]")
        numbers, denominator = numerators(self.first, self.step, start, stop)
        if self.dtype in ("integer", "natural"):
            if numbers.dtype != np.int64:
                raise Error("a range's values pass ±2^62, beyond what int64 holds here")
            return numbers
        if numbers.dtype == np.int64 and np.abs(numbers).max(initial=0) <= 2**53 and denominator <= 2**53:
            return numbers.astype(np.float64) / np.float64(denominator)  # one rounding: exact
        return np.array([n / denominator for n in numbers.tolist()], dtype=np.float64)


def resolve_range(value: Range, column: Any, where: str) -> RangeX:
    """`value` read as its column's type, or SpecError: a moment and a
    duration for `datetime`; a period and "n <period>" for `date` (of the
    column's period) and `calendarPeriod` (of the start's); numbers for
    `double`, whole numbers for `integer` and from 0 for `natural`. The
    step is more than 0."""
    dtype = column.dtype
    what = f"{where}'s range"
    if dtype == "datetime":
        start = parse_moment(value.start, f"{what} start")
        step = parse_duration(value.step, f"{what} step")
        kind = "moment"
    elif dtype in NUMBER_TYPES:
        start = parse_number(value.start, f"{what} start")
        step = parse_number(value.step, f"{what} step")
        if dtype != "double" and (start.denominator != 1 or step.denominator != 1):
            raise SpecError(f"{what}: an {dtype} column's range has whole numbers, not {value.start!r} and "
                            f"{value.step!r}")
        kind = "number"
    elif dtype in CALENDAR_TYPES:
        count, step_kind = parse_calendar_step(value.step, f"{what} step")
        start = parse_period(value.start, f"{what} start")
        wanted = period_kind(column) or start.kind
        if start.kind != wanted or step_kind != wanted:
            whose = f"the column's unit, {wanted}" if dtype == "date" else f"its start's, {start.kind}"
            raise SpecError(f"{what} is in {whose}s: its start {value.start!r} and step {value.step!r} must both be "
                            f"in {wanted}s")
        start, step, kind = start, count, "period"
    else:
        raise SpecError(f"{what}: only an x column of {', '.join(X_TYPES)} may be a range, not {dtype}")
    if step <= 0:
        raise SpecError(f"{what}: its step must be more than 0, not {value.step!r}")
    first = start + value.start_row * step
    if dtype == "natural" and first < 0:
        raise SpecError(f"{what}: a natural column's range begins at 0 or more, not {exact(first)}")
    return RangeX(kind, first, step, dtype)


# --- exact places: order and gaps (section 7.3) ----------------------------------


def exact_key(value: Any, column: Any) -> Any:
    """A stored x value's exact place, as RangeX.key gives a range's:
    seconds since 1970 for a datetime, the number for a number, (period
    kind, the first day's ordinal) for a calendar."""
    dtype = column.dtype
    if dtype == "datetime":
        return Fraction(int(np.asarray(value).astype("datetime64[ns]").view(np.int64)), 10**9)
    if dtype == "date":
        day = _dt.date.fromordinal(_EPOCH + int(np.asarray(value).astype("datetime64[D]").view(np.int64)))
        return period_kind(column), day.toordinal()
    if dtype == "calendarPeriod":
        period = parse_period(value, "a period")
        return period.kind, period.first_day().toordinal()
    return Fraction(value.item() if hasattr(value, "item") else value)


def key_gap(before: Any, after: Any) -> Any:
    """How far `after` is past `before` (exact keys): seconds, numbers or
    days."""
    if isinstance(before, tuple):
        return after[1] - before[1]
    return after - before


def parse_gap(value: Any, column: Any, where: str) -> Any:
    """A table's gapOver in its x column's units: a duration for datetime
    (seconds), "n day" or "n week" for a calendar (days), a number for a
    number column; more than 0."""
    dtype = column.dtype
    if dtype == "datetime":
        gap = parse_duration(value, f"{where}'s gapOver")
    elif dtype in CALENDAR_TYPES:
        match = re.match(r"^(\d+) (day|week)s?$", value) if isinstance(value, str) else None
        if not match:
            raise SpecError(f"{where}'s gapOver is days or weeks between periods' first days, such as \"45 day\", "
                            f"not {value!r}")
        gap = Fraction(int(match.group(1)) * (7 if match.group(2) == "week" else 1))
    elif dtype in NUMBER_TYPES:
        gap = parse_number(value, f"{where}'s gapOver")
    else:
        raise SpecError(f"{where}: gapOver goes with an x column of {', '.join(X_TYPES)}")
    if gap <= 0:
        raise SpecError(f"{where}'s gapOver must be more than 0, not {value!r}")
    return gap


def gap_text(value: Any, what: str) -> Any:
    """A gapOver given as a timedelta or a number, as its text."""
    if isinstance(value, (_dt.timedelta, np.timedelta64)):
        return duration_value_text(value, what)
    return number_text(value, what)


# --- values, vectorised ------------------------------------------------------------

_INT64_SAFE = 2**62


def numerators(first: Fraction, step: Fraction, start: int, stop: int) -> tuple[np.ndarray, int]:
    """(first + row × step for rows `start` to `stop`, as numerators over
    one denominator; that denominator). int64 while every value and
    product stays within ±2^62, else an object array of Python ints."""
    first, step = Fraction(first), Fraction(step)
    denominator = math.lcm(first.denominator, step.denominator)
    a, b = int(first * denominator), int(step * denominator)
    ends = (a, b, a + start * b, a + max(stop - 1, start) * b)
    if all(abs(value) < _INT64_SAFE for value in ends):
        return a + np.arange(start, stop, dtype=np.int64) * b, denominator
    return a + np.arange(start, stop, dtype=np.int64).astype(object) * b, denominator


def round_div(numbers: np.ndarray, denominator: int) -> np.ndarray:
    """numbers / denominator, rounded half up to whole numbers: int64, or
    an object array if one does not fit."""
    if denominator == 1:
        result = numbers
    elif numbers.dtype == np.int64 and denominator < _INT64_SAFE:
        whole, rest = np.divmod(numbers, denominator)
        return whole + (rest >= denominator - rest)
    else:
        result = np.array([(2 * n + denominator) // (2 * denominator) for n in numbers.tolist()], dtype=object)
    if result.dtype == object:
        if all(-2**63 < n < 2**63 for n in result.tolist()):
            return result.astype(np.int64)
    return result


_EPOCH_ORDINAL = 719163  # date(1970, 1, 1).toordinal()
_MONTHS_IN = {"month": 1, "quarter": 3, "year": 12}


def period_first_days(kind: str, ordinals: np.ndarray) -> np.ndarray:
    """Days since 1970 (int64) of the first day of each period of `kind`
    (Period ordinals)."""
    if kind == "day":
        return ordinals - _EPOCH_ORDINAL
    if kind == "week":
        return ordinals * 7 + 1 - _EPOCH_ORDINAL
    months = ordinals * _MONTHS_IN[kind] - 1970 * 12
    return months.astype("datetime64[M]").astype("datetime64[D]").view(np.int64)


def periods_text(first: Period, step: int, rows: np.ndarray) -> np.ndarray:
    """The text of the periods `first` + row × `step`, as Period gives it."""
    ordinals = first.ordinal + rows * step
    kind = first.kind
    if kind == "day":
        text = np.datetime_as_string((ordinals - _EPOCH_ORDINAL).astype("datetime64[D]"), unit="D")
    elif kind == "month":
        text = np.datetime_as_string((ordinals - 1970 * 12).astype("datetime64[M]"), unit="M")
    elif kind == "year":
        text = np.datetime_as_string((ordinals - 1970).astype("datetime64[Y]"), unit="Y")
    elif kind == "quarter":
        years = np.datetime_as_string((ordinals // 4 - 1970).astype("datetime64[Y]"), unit="Y")
        text = np.char.add(np.char.add(years, "-Q"), (ordinals % 4 + 1).astype(str))
    else:  # week: its Monday's ordinal is ordinal × 7 + 1; its ISO year is its Thursday's
        thursdays = (ordinals * 7 + 4 - _EPOCH_ORDINAL).astype("datetime64[D]")
        years = thursdays.astype("datetime64[Y]")
        weeks = (thursdays - years.astype("datetime64[D]")).astype(np.int64) // 7 + 1
        text = np.char.add(np.char.add(np.datetime_as_string(years, unit="Y"), "-W"),
                           np.char.zfill(weeks.astype(str), 2))
    return np.asarray(text, dtype=object)


# --- numbers counted from an origin (a stored datetime array's unit) --------------


def counted_moments(values: np.ndarray, unit: str, origin: str, nullable: bool, where: str, row: int) -> np.ndarray:
    """A stored datetime array's numbers as datetime64[ns]: `origin` +
    value × `unit`, each to the nearest nanosecond. NaN is no value (NaT),
    allowed only when `nullable`; infinity, and a moment past what
    datetime64[ns] holds, raise SourceChangedError naming the row."""
    from .errors import SourceChangedError

    origin_ns = parse_moment(origin, "origin") * 10**9
    if origin_ns.denominator != 1:
        raise SourceChangedError(f"{where}: origin {origin!r} is not a whole number of nanoseconds")
    scale = int(SECONDS[unit] * 10**9)  # ns per unit: a whole number from ns to day
    missing = np.zeros(len(values), dtype=bool)
    with np.errstate(invalid="ignore", over="ignore"):
        if values.dtype.kind == "f":
            missing = np.isnan(values)
            bad = ~np.isfinite(values) & ~missing
            if bad.any():
                at = int(np.argmax(bad))
                raise SourceChangedError(f"{where}, row {row + at}: {values[at]!r} is not a time")
            if missing.any() and not nullable:
                at = int(np.argmax(missing))
                raise SourceChangedError(f"{where}, row {row + at} has no value, and the column is not nullable")
            filled = np.where(missing, 0.0, values.astype(np.float64))
            whole = np.floor(filled)
            limit = 2**63 / scale
            if (np.abs(whole) >= limit).any():
                at = int(np.argmax(np.abs(whole) >= limit))
                raise SourceChangedError(f"{where}, row {row + at}: {values[at]!r} {unit} is past what "
                                         "datetime64[ns] holds")
            ns = whole.astype(np.int64) * scale + np.floor((filled - whole) * scale + 0.5).astype(np.int64)
        else:
            numbers = values.astype(object) if values.dtype == np.uint64 else values.astype(np.int64)
            if values.dtype == np.uint64 or (np.abs(numbers) >= 2**63 // scale).any():
                big = [i for i, v in enumerate(values.tolist()) if abs(int(v)) * scale >= 2**63]
                if big:
                    raise SourceChangedError(f"{where}, row {row + big[0]}: {values[big[0]]!r} {unit} is past what "
                                             "datetime64[ns] holds")
                numbers = np.asarray(numbers, dtype=np.int64)
            ns = numbers * scale
    origin_int = int(origin_ns)
    total = ns.astype(object) + origin_int if abs(origin_int) >= 2**62 or (np.abs(ns) >= 2**62).any() else None
    if total is not None:
        out_of_range = [i for i, v in enumerate(total.tolist()) if not -2**63 < v < 2**63]
        if out_of_range:
            at = out_of_range[0]
            raise SourceChangedError(f"{where}, row {row + at}: {values[at]!r} {unit} from {origin} is past what "
                                     "datetime64[ns] holds (the years 1678 to 2262)")
        ns = total.astype(np.int64)
    else:
        ns = ns + origin_int
    ns[missing] = np.iinfo(np.int64).min
    return ns.view("datetime64[ns]")
