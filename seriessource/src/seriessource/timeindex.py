"""Where rows are in time: exact numbers, moments, periods, and the eight
kinds of index (doc/seriessource.md, sections 7.2, 7.3 and 7.5).

Every time is an exact `Fraction`: of a second since 1970-01-01T00:00:00Z
for a moment, of a second for an elapsed time, a plain `Fraction` for the
numbers of `regularInt` and `regularFloat`. A calendar period is a kind and
an ordinal, so stepping by periods is integer arithmetic.
"""

from __future__ import annotations

import datetime as _dt
import decimal as _decimal
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from .arrays import _expect_object, _optional, _plain_int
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

SECONDS = {"ns": Fraction(1, 10**9), "us": Fraction(1, 10**6), "ms": Fraction(1, 1000), "s": Fraction(1),
           "min": Fraction(60), "h": Fraction(3600)}


def parse_duration(text: Any, what: str) -> Fraction:
    """A number and a unit (`ns`, `us`, `ms`, `s`, `min`, `h`), in seconds."""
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


@dataclass(frozen=True, repr=False)
class TimePoint:
    """A moment (`clock`, seconds since 1970) or an elapsed time (seconds)."""

    clock: bool
    seconds: Fraction

    def json(self) -> dict[str, str]:
        return {"moment" if self.clock else "elapsed": exact(self.seconds)}


def parse_start(text: Any, what: str) -> TimePoint:
    """A time index's start: a moment, or an elapsed time ("0 s")."""
    if not isinstance(text, str):
        raise SpecError(f"{what} is a moment (\"2026-12-18T09:00:00Z\") or an elapsed time (\"0 s\"), not {text!r}")
    if _MOMENT.match(text) or re.match(r"^\d{4}-", text):
        return TimePoint(True, parse_moment(text, what))
    return TimePoint(False, parse_duration(text, what))


# --- Python and numpy values, as the text a spec holds ------------------------
#
# Index fields are text ("2026-12-18T09:00:00Z", "1 ms", "0.25", "2024-01").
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
    """A number as the text a regularFloat holds: an int as it is; a float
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


def time_text(value: Any, what: str) -> Any:
    """A start as the text a time index holds: an aware datetime or a
    datetime64 (taken as UTC) as a moment; a timedelta or timedelta64 as
    an elapsed time. Text, and anything else, as it was."""
    moment = _moment_seconds(value, what)
    if moment is not None:
        return moment_text(moment, what)
    elapsed = _duration_seconds(value, what)
    if elapsed is not None:
        return duration_text(elapsed)
    return value


def duration_value_text(value: Any, what: str) -> Any:
    """A step or gapOver as a duration's text: a timedelta or timedelta64.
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
    """A calendar period: its kind and its number among periods of that kind
    (days and weeks from 0001-01-01, months from year 0, and so on)."""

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


def _label(value: Any, what: str) -> None:
    if value is not None and not isinstance(value, str):
        raise SpecError(f"{what}'s unit is text")


# --- where a part's rows are -------------------------------------------------


@dataclass(frozen=True, repr=False)
class PartIndex:
    """Exactly where a part's rows are (section 7.4): `first`, the place of
    its first row, and `step` for a regular index; `column` (with `start`
    and `unit` when it holds numbers) for an irregular one.

    `first` and `start` are `Fraction`s of a second (since 1970 when
    `clock`), `Fraction`s for regularInt and regularFloat, a period string
    for a calendar, or the position of the first row for `none`. `step` is
    a `Fraction` of a second, a `Fraction`, or a whole number of periods."""

    kind: str
    first: Any = None
    step: Any = None
    clock: bool | None = None
    column: str | None = None
    start: Fraction | None = None
    unit: str | None = None


# --- the indexes --------------------------------------------------------------


class Index:
    """What every kind of index has."""

    kind: str
    regular: bool = False
    column: str | None = None
    _FIELDS: dict[str, str] = {}
    _DEFAULTS: dict[str, Any] = {}  # JSON fields left out that mean these values

    def __repr__(self) -> str:
        fields = ", ".join(f"{name}={getattr(self, name)!r}" for name in self._FIELDS
                           if getattr(self, name) is not None)
        return f"{type(self).__name__}({fields})"

    def to_json(self) -> dict[str, Any]:
        obj: dict[str, Any] = {"kind": self.kind}
        for name, key in self._FIELDS.items():
            value = getattr(self, name)
            if value is not None:
                obj[key] = value
        return obj

    def filled_json(self) -> dict[str, Any]:
        """The JSON form with the fields left out that have a plain default
        filled in, so leaving one out and writing its default are one
        index (templateSha256)."""
        return {**self._DEFAULTS, **self.to_json()}

    # -- parts (section 7.3)

    def start_text(self, value: Any, where: str) -> Any:
        """A part's `start` as the index holds it: Python and numpy values
        converted as the index's own start is (Table does this)."""
        return value

    def check_part(self, start: Any, start_row: Any, where: str) -> None:
        """A part's own `start` and `startRow`, or SpecError."""
        if start is not None or start_row is not None:
            raise SpecError(f"{where}: a {self.kind} index takes every time from its column, so its parts have "
                            "no start or startRow")

    def place(self, start: Any, start_row: Any) -> Any:
        """The exact place of a part's first row, for ordering and identity."""
        return None

    def first_json(self, start: Any, start_row: Any) -> dict[str, str] | None:
        """A part's `first` in `dataSha256` (section 7.5)."""
        return None

    def identity_json(self) -> dict[str, Any]:
        """Every field but `start`, normalised and with defaults filled in."""
        raise NotImplementedError

    def part_index(self, start: Any, start_row: Any, position: int) -> PartIndex:
        return PartIndex(self.kind, column=self.column, unit=getattr(self, "unit", None))


class _Regular(Index):
    regular = True

    def _start_value(self, text: Any, where: str) -> Any:
        raise NotImplementedError

    def check_part(self, start: Any, start_row: Any, where: str) -> None:
        if start_row is not None and (not _plain_int(start_row) or start_row < 0):
            raise SpecError(f"{where}: startRow is a whole number from 0")
        if start is not None:
            mine, table = self._start_value(start, f"{where}'s start"), self._start_value(self._table_start(), "start")
            if self._kind_of(mine) != self._kind_of(table):
                raise SpecError(f"{where}'s start {start!r} is not the same kind of time as the table's "
                                f"{self._table_start()!r}")

    def _table_start(self) -> Any:
        return self.start

    def _kind_of(self, value: Any) -> Any:
        return None

    def place(self, start: Any, start_row: Any) -> Any:
        """The first row's place: start + startRow × step, exactly."""
        value = self._start_value(self._table_start() if start is None else start, "start")
        return self._add(value, start_row or 0)

    def _add(self, value: Any, rows: int) -> Any:
        raise NotImplementedError

    def last(self, first: Any, count: int) -> Any:
        """The place of a part's last row."""
        return self._add(first, count - 1)

    def next(self, place: Any) -> Any:
        """The place one step after `place`."""
        return self._add(place, 1)


@dataclass(frozen=True, repr=False)
class RegularTime(_Regular):
    """Evenly spaced times: row n is at start + n × step (section 7.2)."""

    start: str | None = None  # a moment or an elapsed time; default "0 s"
    step: str | None = None  # a duration
    kind = "regularTime"
    _FIELDS = {"start": "start", "step": "step"}

    def __post_init__(self) -> None:
        if self.step is None:
            raise SpecError("a regularTime index needs a step, such as \"1 ms\"")
        object.__setattr__(self, "step", duration_value_text(self.step, "a regularTime index's step"))
        object.__setattr__(self, "start", self.start_text(self.start, "a regularTime index's start"))
        self._start_value(self._table_start(), "a regularTime index's start")
        if self._step() <= 0:
            raise SpecError(f"a regularTime index's step must be more than 0, not {self.step!r}")

    def _table_start(self) -> str:
        return "0 s" if self.start is None else self.start

    def start_text(self, value: Any, where: str) -> Any:
        return time_text(value, where)

    def _step(self) -> Fraction:
        return parse_duration(self.step, "a regularTime index's step")

    def _start_value(self, text: Any, where: str) -> TimePoint:
        return parse_start(text, where)

    def _kind_of(self, value: TimePoint) -> bool:
        return value.clock

    def _add(self, value: TimePoint, rows: int) -> TimePoint:
        return TimePoint(value.clock, value.seconds + rows * self._step())

    def first_json(self, start: Any, start_row: Any) -> dict[str, str]:
        return self.place(start, start_row).json()

    def identity_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "step": {"seconds": exact(self._step())}}

    def part_index(self, start: Any, start_row: Any, position: int) -> PartIndex:
        first = self.place(start, start_row)
        return PartIndex(self.kind, first=first.seconds, step=self._step(), clock=first.clock)


@dataclass(frozen=True, repr=False)
class IrregularTime(Index):
    """Times from a column: date-times, or numbers in `unit` counted from
    `start` (default "0 s"); a part may have its own `start`."""

    column: str = ""
    unit: str | None = None  # ns, us, ms, s, min, h: the column holds numbers
    start: str | None = None
    gap_over: str | None = None
    kind = "irregularTime"
    _FIELDS = {"column": "column", "unit": "unit", "start": "start", "gap_over": "gapOver"}

    def __post_init__(self) -> None:
        if not isinstance(self.column, str) or not self.column:
            raise SpecError("an irregularTime index names its column")
        if self.unit is not None and self.unit not in SECONDS:
            raise SpecError(f"an irregularTime index's unit is one of {', '.join(SECONDS)}, not {self.unit!r}")
        object.__setattr__(self, "start", self.start_text(self.start, "an irregularTime index's start"))
        object.__setattr__(self, "gap_over", duration_value_text(self.gap_over, "gapOver"))
        if self.start is not None:
            if self.unit is None:
                raise SpecError("an irregularTime index over a column of date-times has no start: each value is "
                                "a moment")
            parse_start(self.start, "an irregularTime index's start")
        if self.gap_over is not None and parse_duration(self.gap_over, "gapOver") <= 0:
            raise SpecError("gapOver must be more than 0")

    def start_text(self, value: Any, where: str) -> Any:
        return time_text(value, where)

    def _start(self, start: Any) -> TimePoint:
        return parse_start(start if start is not None else (self.start or "0 s"), "start")

    def check_part(self, start: Any, start_row: Any, where: str) -> None:
        if start_row is not None:
            raise SpecError(f"{where}: an irregularTime index has no startRow; its times are its column's")
        if start is not None:
            if self.unit is None:
                raise SpecError(f"{where}: an irregularTime index over date-times takes every time from its "
                                "column, so its parts have no start")
            if self._start(start).clock != self._start(None).clock:
                raise SpecError(f"{where}'s start {start!r} is not the same kind of time as the table's")

    def place(self, start: Any, start_row: Any) -> TimePoint | None:
        return self._start(start) if self.unit is not None else None

    def first_json(self, start: Any, start_row: Any) -> dict[str, str] | None:
        place = self.place(start, start_row)
        return None if place is None else place.json()

    def identity_json(self) -> dict[str, Any]:
        obj: dict[str, Any] = {"kind": self.kind, "column": self.column}
        if self.unit is not None:
            obj["unit"] = self.unit
        if self.gap_over is not None:
            obj["gapOver"] = {"seconds": exact(parse_duration(self.gap_over, "gapOver"))}
        return obj

    def part_index(self, start: Any, start_row: Any, position: int) -> PartIndex:
        if self.unit is None:
            return PartIndex(self.kind, column=self.column, clock=True)
        place = self._start(start)
        return PartIndex(self.kind, column=self.column, start=place.seconds, clock=place.clock, unit=self.unit)


@dataclass(frozen=True, repr=False)
class RegularCalendar(_Regular):
    """Evenly spaced calendar periods: `start` a period, `step` a count of
    periods of the same kind ("3 month")."""

    start: str | None = None
    step: str | None = None
    render_anchor: str | None = None
    time_zone: str | None = None
    kind = "regularCalendar"
    _FIELDS = {"start": "start", "step": "step", "render_anchor": "renderAnchor", "time_zone": "timeZone"}

    def __post_init__(self) -> None:
        if self.start is None or self.step is None:
            raise SpecError("a regularCalendar index needs a start (a period, such as \"2024-01\") and a step "
                            "(such as \"1 month\")")
        count, kind = parse_calendar_step(self.step, "a regularCalendar index's step")
        object.__setattr__(self, "start", period_text(self.start, kind, "a regularCalendar index's start"))
        start = parse_period(self.start, "a regularCalendar index's start")
        if kind != start.kind:
            raise SpecError(f"a regularCalendar index's step is in its start's periods: {start.kind}s, not "
                            f"{kind}s ({self.step!r})")
        _anchor(self.render_anchor, "a regularCalendar index")
        _time_zone(self.time_zone, "a regularCalendar index's timeZone")

    def start_text(self, value: Any, where: str) -> Any:
        return period_text(value, parse_calendar_step(self.step, "step")[1], where)

    def _start_value(self, text: Any, where: str) -> Period:
        return parse_period(text, where)

    def _kind_of(self, value: Period) -> str:
        return value.kind

    def _count(self) -> int:
        return parse_calendar_step(self.step, "step")[0]

    def _add(self, value: Period, rows: int) -> Period:
        return value + rows * self._count()

    def first_json(self, start: Any, start_row: Any) -> dict[str, str]:
        return {"period": str(self.place(start, start_row))}

    def identity_json(self) -> dict[str, Any]:
        count, kind = parse_calendar_step(self.step, "step")
        obj: dict[str, Any] = {"kind": self.kind, "step": f"{count} {kind}",
                               "renderAnchor": self.render_anchor or "periodStart"}
        if self.time_zone is not None:
            obj["timeZone"] = self.time_zone
        return obj

    def part_index(self, start: Any, start_row: Any, position: int) -> PartIndex:
        return PartIndex(self.kind, first=str(self.place(start, start_row)), step=self._count())


@dataclass(frozen=True, repr=False)
class IrregularCalendar(Index):
    """Periods from a column: `calendarPeriod` values, or `date`s that are
    each the first day of a period of kind `unit`."""

    column: str = ""
    unit: str | None = None  # day, week, month, quarter, year: the column holds dates
    render_anchor: str | None = None
    time_zone: str | None = None
    kind = "irregularCalendar"
    _FIELDS = {"column": "column", "unit": "unit", "render_anchor": "renderAnchor", "time_zone": "timeZone"}

    def __post_init__(self) -> None:
        if not isinstance(self.column, str) or not self.column:
            raise SpecError("an irregularCalendar index names its column")
        if self.unit is not None and self.unit not in PERIODS:
            raise SpecError(f"an irregularCalendar index's unit is one of {', '.join(PERIODS)}, not {self.unit!r}")
        _anchor(self.render_anchor, "an irregularCalendar index")
        _time_zone(self.time_zone, "an irregularCalendar index's timeZone")

    def identity_json(self) -> dict[str, Any]:
        obj: dict[str, Any] = {"kind": self.kind, "column": self.column,
                               "renderAnchor": self.render_anchor or "periodStart"}
        for name, key in (("unit", "unit"), ("time_zone", "timeZone")):
            if getattr(self, name) is not None:
                obj[key] = getattr(self, name)
        return obj


class _RegularNumber(_Regular):
    unit: str | None

    def _kind_of(self, value: Fraction) -> str:
        return "number"

    def _add(self, value: Fraction, rows: int) -> Fraction:
        return value + rows * self._step()

    def first_json(self, start: Any, start_row: Any) -> dict[str, str]:
        return {"value": exact(self.place(start, start_row))}

    def identity_json(self) -> dict[str, Any]:
        obj: dict[str, Any] = {"kind": self.kind, "step": exact(self._step())}
        if self.unit is not None:
            obj["unit"] = self.unit
        return obj

    def part_index(self, start: Any, start_row: Any, position: int) -> PartIndex:
        return PartIndex(self.kind, first=self.place(start, start_row), step=self._step(), unit=self.unit)


@dataclass(frozen=True, repr=False)
class RegularInt(_RegularNumber):
    """Evenly spaced whole numbers: row n is start + n × step."""

    start: int | None = None  # default 0
    step: int | None = None  # default 1
    unit: str | None = None
    kind = "regularInt"
    _FIELDS = {"start": "start", "step": "step", "unit": "unit"}
    _DEFAULTS = {"start": 0, "step": 1}

    def __post_init__(self) -> None:
        for name in ("start", "step"):
            if getattr(self, name) is not None and not _plain_int(getattr(self, name)):
                raise SpecError(f"a regularInt index's {name} is a whole number")
            if getattr(self, name) is not None:
                object.__setattr__(self, name, int(getattr(self, name)))
        if self._step() <= 0:
            raise SpecError("a regularInt index's step must be more than 0")
        _label(self.unit, "a regularInt index")

    def _table_start(self) -> int:
        return 0 if self.start is None else self.start

    def start_text(self, value: Any, where: str) -> Any:
        return int(value) if _plain_int(value) else value

    def _start_value(self, text: Any, where: str) -> Fraction:
        if not _plain_int(text):
            raise SpecError(f"{where} is a whole number")
        return Fraction(int(text))

    def _step(self) -> Fraction:
        return Fraction(1 if self.step is None else int(self.step))


@dataclass(frozen=True, repr=False)
class RegularFloat(_RegularNumber):
    """Evenly spaced numbers, written exactly as decimal strings."""

    start: str | None = None  # default "0"
    step: str | None = None
    unit: str | None = None
    kind = "regularFloat"
    _FIELDS = {"start": "start", "step": "step", "unit": "unit"}
    _DEFAULTS = {"start": "0"}

    def __post_init__(self) -> None:
        if self.step is None:
            raise SpecError("a regularFloat index needs a step, such as \"0.25\"")
        object.__setattr__(self, "step", number_text(self.step, "a regularFloat index's step"))
        object.__setattr__(self, "start", number_text(self.start, "a regularFloat index's start"))
        parse_number(self._table_start(), "a regularFloat index's start")
        if self._step() <= 0:
            raise SpecError("a regularFloat index's step must be more than 0")
        _label(self.unit, "a regularFloat index")

    def _start_value(self, text: Any, where: str) -> Fraction:
        return parse_number(text, where)

    def start_text(self, value: Any, where: str) -> Any:
        return number_text(value, where)

    def _table_start(self) -> str:
        return "0" if self.start is None else self.start

    def _step(self) -> Fraction:
        return parse_number(self.step, "a regularFloat index's step")


@dataclass(frozen=True, repr=False)
class IrregularArray(Index):
    """Places from a column of any type, in any order."""

    column: str = ""
    unit: str | None = None
    kind = "irregularArray"
    _FIELDS = {"column": "column", "unit": "unit"}

    def __post_init__(self) -> None:
        if not isinstance(self.column, str) or not self.column:
            raise SpecError("an irregularArray index names its column")
        _label(self.unit, "an irregularArray index")

    def identity_json(self) -> dict[str, Any]:
        obj: dict[str, Any] = {"kind": self.kind, "column": self.column}
        if self.unit is not None:
            obj["unit"] = self.unit
        return obj


@dataclass(frozen=True, repr=False)
class NoIndex(Index):
    """No time: rows are placed by their position."""

    kind = "none"

    def identity_json(self) -> dict[str, Any]:
        return {"kind": self.kind}

    def part_index(self, start: Any, start_row: Any, position: int) -> PartIndex:
        return PartIndex(self.kind, first=position)


INDEXES: dict[str, type] = {cls.kind: cls for cls in (RegularTime, IrregularTime, RegularCalendar,
                                                      IrregularCalendar, RegularInt, RegularFloat,
                                                      IrregularArray, NoIndex)}


def index_from_json(obj: Any) -> Index:
    if not isinstance(obj, dict):
        raise SpecError("an index is a JSON object")
    cls = INDEXES.get(obj.get("kind"))
    if cls is None:
        raise SpecError(f"an index's kind is one of {', '.join(INDEXES)}, not {obj.get('kind')!r}")
    fields = cls._FIELDS
    _expect_object(obj, f"{cls.kind} index", {"kind", *fields.values()})
    kinds = {"regularInt": int}
    args = {}
    for name, key in fields.items():
        kind = kinds.get(cls.kind, str) if name in ("start", "step") else str
        if key in obj and obj[key] is not None:
            args[name] = _optional(obj, key, kind, f"{cls.kind} index")
    return cls(**args)


__all__ = ["RegularTime", "IrregularTime", "RegularCalendar", "IrregularCalendar", "RegularInt", "RegularFloat",
           "IrregularArray", "NoIndex", "PartIndex", "Index", "index_from_json"]
