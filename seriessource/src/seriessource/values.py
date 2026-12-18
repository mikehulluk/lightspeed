"""Values given to `RecordingWriter`, made the one form each column type is
written from (doc/seriessource.md, sections 7.1 and 12.4).

Every column type has one normal form, whatever it was given as:

| `dtype` | normal form | no value |
|---|---|---|
| `double` | float64, or float32 if given float32 | NaN |
| `integer`, `natural`, category codes | int64; float64 if nullable | NaN |
| `boolean` | uint8 0 or 1; float64 if nullable | NaN |
| `datetime` | `datetime64[ns]` (UTC) | NaT |
| `date` | `datetime64[D]` | NaT |
| `text`, `calendarPeriod`, a CSV category without categories | object array of `str` | None |

Anything that could be read back as something other than what was meant is
refused (`ValueError` or `TypeError`): a date-time without a time zone, no
value in a column that is not nullable, a number a type cannot hold
exactly.
"""

from __future__ import annotations

import datetime as _dt
import math
from typing import Any

import numpy as np

from .csvarrays import _CellError, _convert, _period_exists

_EPOCH = _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc)
_NAT = np.datetime64("NaT")
_EXACT = 2**53


def as_input(values: Any, where: str) -> np.ndarray:
    """A 1-D numpy array of what was given. A pandas date-time column
    without a time zone is refused here, before numpy would take it as UTC."""
    module = type(values).__module__ or ""
    dtype = getattr(values, "dtype", None)
    if module.startswith("pandas") and getattr(dtype, "kind", None) == "M" and getattr(dtype, "tz", None) is None:
        raise ValueError(f"{where}: these date-times have no time zone: give a time zone "
                         "(tz_localize), or use a date column")
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{where}: values are a 1-D sequence, not {array.ndim}-D")
    return array


def _no_value(value: Any) -> bool:
    return value is None or (isinstance(value, (float, np.floating)) and math.isnan(value)) or \
        (isinstance(value, np.datetime64) and np.isnat(value))


def _refuse_missing(mask: np.ndarray, nullable: bool, where: str, column: str) -> None:
    if not nullable and mask.any():
        row = int(np.argmax(mask))
        raise ValueError(f"{where}, row {row} has no value, and column {column!r} is not nullable "
                         "(say nullable=True on its ss.Column)")


def normal(values: np.ndarray, dtype: str, nullable: bool, column: str, where: str, *,
           categories: dict[int, str] | None = None, strings: bool = False) -> np.ndarray:
    """`values` in the normal form of a column of `dtype`. `categories`: a
    category column's code for each label; `strings`: a category column
    without categories, held as text (CSV)."""
    if dtype == "double":
        return _double(values, nullable, column, where)
    if dtype in ("integer", "natural") or (dtype == "category" and not strings):
        return _whole(values, dtype, nullable, column, where, categories)
    if dtype == "boolean":
        return _boolean(values, nullable, column, where)
    if dtype == "datetime":
        return _datetime(values, nullable, column, where)
    if dtype == "date":
        return _date(values, nullable, column, where)
    return _strings(values, dtype, nullable, column, where)


def _double(values: np.ndarray, nullable: bool, column: str, where: str) -> np.ndarray:
    kind = values.dtype.kind
    if kind == "f":
        if values.dtype.itemsize in (4, 8):
            return values
        if values.dtype.itemsize == 2:
            return values.astype(np.float64)  # exact
        raise TypeError(f"{where}: {values.dtype} values do not fit a double column exactly; give float64")
    if kind in "iu":
        if values.size and ((values > _EXACT).any() or (kind == "i" and (values < -_EXACT).any())):
            raise ValueError(f"{where}: a whole number beyond 2^53 cannot be held exactly by a double column")
        return values.astype(np.float64)
    if kind == "O":
        out = np.empty(len(values), dtype=np.float64)
        _refuse_missing(np.array([value is None for value in values.tolist()], dtype=bool), nullable, where, column)
        for row, value in enumerate(values.tolist()):
            if value is None:
                out[row] = np.nan
            elif isinstance(value, (float, int, np.floating, np.integer)) and not isinstance(value, (bool, np.bool_)):
                if isinstance(value, (int, np.integer)) and abs(int(value)) > _EXACT:
                    raise ValueError(f"{where}, row {row}: {value} is beyond 2^53, which a double column cannot hold "
                                     "exactly")
                out[row] = value
            else:
                raise TypeError(f"{where}, row {row}: {value!r} is not a number")
        return out
    raise TypeError(f"{where}: a double column takes numbers, not {values.dtype} values")


def _whole(values: np.ndarray, dtype: str, nullable: bool, column: str, where: str,
           categories: dict[int, str] | None) -> np.ndarray:
    """Whole numbers: int64, or float64 with NaN for no value if nullable.
    A category column with categories takes its codes or its labels."""
    kind = values.dtype.kind
    labels = {label: code for code, label in (categories or {}).items()}
    if kind in "iu":
        if kind == "u" and values.size and values.max() > np.iinfo(np.int64).max:
            raise ValueError(f"{where}: a value beyond 2^63 - 1 does not fit an {dtype} column")
        whole = values.astype(np.int64)
        missing = np.zeros(len(values), dtype=bool)
    elif kind == "f":
        missing = np.isnan(values)
        good = ~missing
        if (~np.isfinite(values[good])).any() or (np.floor(values[good]) != values[good]).any():
            row = int(np.flatnonzero(good)[np.argmax((~np.isfinite(values[good])) |
                                                      (np.floor(values[good]) != values[good]))])
            raise ValueError(f"{where}, row {row}: {values[row]!r} is not a whole number")
        whole = np.where(missing, 0, values).astype(np.int64)
    elif kind in "OUS":
        whole = np.zeros(len(values), dtype=np.int64)
        missing = np.zeros(len(values), dtype=bool)
        for row, value in enumerate(values.tolist()):
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            if _no_value(value):
                missing[row] = True
            elif isinstance(value, str) and dtype == "category":
                if value not in labels:
                    if dtype == "category" and categories is None:
                        raise ValueError(f"{where}, row {row}: {value!r} is text, but column {column!r} holds codes: "
                                         "declare its categories={code: label} to write labels")
                    raise ValueError(f"{where}, row {row}: {value!r} is not one of column {column!r}'s categories")
                whole[row] = labels[value]
            elif isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
                if not -(2**63) <= int(value) < 2**63:
                    raise ValueError(f"{where}, row {row}: {value} does not fit in 64 bits")
                whole[row] = int(value)
            elif isinstance(value, (float, np.floating)) and math.isfinite(value) and float(value).is_integer():
                whole[row] = int(value)
            else:
                raise TypeError(f"{where}, row {row}: {value!r} is not a whole number")
    else:
        raise TypeError(f"{where}: an {dtype} column takes whole numbers, not {values.dtype} values")
    _refuse_missing(missing, nullable, where, column)
    if dtype == "natural" and (whole[~missing] < 0).any():
        row = int(np.argmax((whole < 0) & ~missing))
        raise ValueError(f"{where}, row {row}: {whole[row]} is not a whole number from 0")
    if categories is not None:
        known = np.isin(whole, np.fromiter(categories, dtype=np.int64))
        if (~known & ~missing).any():
            row = int(np.argmax(~known & ~missing))
            raise ValueError(f"{where}, row {row}: {whole[row]} is not one of column {column!r}'s category codes")
    if not nullable:
        return whole
    if (np.abs(whole[~missing]) > _EXACT).any():
        row = int(np.argmax((np.abs(whole) > _EXACT) & ~missing))
        raise ValueError(f"{where}, row {row}: {whole[row]} is beyond 2^53, which a nullable column holds as float64 "
                         "and so not exactly")
    out = whole.astype(np.float64)
    out[missing] = np.nan
    return out


def _boolean(values: np.ndarray, nullable: bool, column: str, where: str) -> np.ndarray:
    kind = values.dtype.kind
    if kind == "b":
        bits, missing = values.astype(np.uint8), np.zeros(len(values), dtype=bool)
    elif kind in "iuf":
        missing = np.isnan(values) if kind == "f" else np.zeros(len(values), dtype=bool)
        wrong = ~missing & (values != 0) & (values != 1)
        if wrong.any():
            raise ValueError(f"{where}, row {int(np.argmax(wrong))}: {values[int(np.argmax(wrong))]!r} is not true "
                             "or false (or 1 or 0)")
        bits = np.where(missing, 0, values).astype(np.uint8)
    elif kind == "O":
        bits = np.zeros(len(values), dtype=np.uint8)
        missing = np.zeros(len(values), dtype=bool)
        for row, value in enumerate(values.tolist()):
            if _no_value(value):
                missing[row] = True
            elif isinstance(value, (bool, np.bool_)) or (isinstance(value, (int, np.integer)) and value in (0, 1)):
                bits[row] = bool(value)
            else:
                raise TypeError(f"{where}, row {row}: {value!r} is not true or false")
    else:
        raise TypeError(f"{where}: a boolean column takes true and false, not {values.dtype} values")
    _refuse_missing(missing, nullable, where, column)
    if not nullable:
        return bits
    out = bits.astype(np.float64)
    out[missing] = np.nan
    return out


_NAIVE = "has no time zone: give a time zone, or use date"


def _moment(value: Any, row: int, where: str) -> int | None:
    """One value as nanoseconds since 1970 UTC, or None for no value."""
    if _no_value(value):
        return None
    if isinstance(value, np.datetime64):
        unit = np.datetime_data(value.dtype)[0]
        if unit in ("Y", "M", "W", "D", "generic"):
            raise ValueError(f"{where}, row {row}: {value!r} is a date, not a moment: use a date column")
        return int(value.astype("datetime64[ns]").astype(np.int64))
    if isinstance(value, _dt.datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{where}, row {row}: {value!r} {_NAIVE}")
        nanoseconds = getattr(value, "value", None)  # a pandas Timestamp keeps nanoseconds here
        if isinstance(nanoseconds, int):
            return nanoseconds
        delta = value - _EPOCH
        return ((delta.days * 86400 + delta.seconds) * 10**6 + delta.microseconds) * 1000
    if isinstance(value, _dt.date):
        raise ValueError(f"{where}, row {row}: {value!r} is a date, not a moment: use a date column")
    if isinstance(value, str):
        try:
            return int(_convert([value], "datetime", False, ".").astype(np.int64)[0])
        except _CellError as error:
            problem = str(error)
        try:
            _convert([value + "Z"], "datetime", False, ".")
        except _CellError:
            raise ValueError(f"{where}, row {row}: {problem}") from None
        raise ValueError(f"{where}, row {row}: {value!r} {_NAIVE}")
    raise TypeError(f"{where}, row {row}: {value!r} is not a date and time")


def _datetime(values: np.ndarray, nullable: bool, column: str, where: str) -> np.ndarray:
    if values.dtype.kind == "M":  # numpy date-times: nanoseconds since 1970, UTC
        unit = np.datetime_data(values.dtype)[0]
        if unit in ("Y", "M", "W", "D", "generic"):
            raise ValueError(f"{where}: {values.dtype} values are dates, not moments: use a date column")
        out = values.astype("datetime64[ns]")
        known = ~np.isnat(values)
        if (out[known].astype(values.dtype) != values[known]).any() or np.isnat(out[known]).any():
            raise ValueError(f"{where}: a date-time beyond 1678 to 2261, which nanoseconds since 1970 cannot hold")
    elif values.dtype.kind in "OUS":
        out = np.empty(len(values), dtype="datetime64[ns]")
        for row, value in enumerate(values.tolist()):
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            nanoseconds = _moment(value, row, where)
            if nanoseconds is not None and not -(2**63) < nanoseconds < 2**63:
                raise ValueError(f"{where}, row {row}: {value!r} is beyond 1678 to 2261, which nanoseconds since "
                                 "1970 cannot hold")
            out[row] = _NAT if nanoseconds is None else np.datetime64(nanoseconds, "ns")
    else:
        raise TypeError(f"{where}: a datetime column takes date-times with a time zone (or numpy datetime64, "
                        f"which are UTC), not {values.dtype} values")
    _refuse_missing(np.isnat(out), nullable, where, column)
    return out


def _date(values: np.ndarray, nullable: bool, column: str, where: str) -> np.ndarray:
    if values.dtype.kind == "M":
        if np.datetime_data(values.dtype)[0] != "D":
            raise ValueError(f"{where}: {values.dtype} values are not days: give datetime64[D], or use a datetime "
                             "column")
        out = values
    elif values.dtype.kind in "OUS":
        out = np.empty(len(values), dtype="datetime64[D]")
        for row, value in enumerate(values.tolist()):
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            if _no_value(value):
                out[row] = _NAT
            elif isinstance(value, _dt.datetime):
                raise ValueError(f"{where}, row {row}: {value!r} is a date and time: use a datetime column")
            elif isinstance(value, _dt.date):
                out[row] = np.datetime64(value, "D")
            elif isinstance(value, np.datetime64):
                if np.datetime_data(value.dtype)[0] != "D":
                    raise ValueError(f"{where}, row {row}: {value!r} is not a day")
                out[row] = value
            elif isinstance(value, str):
                try:
                    out[row] = _convert([value], "date", False, ".")[0]
                except _CellError as error:
                    raise ValueError(f"{where}, row {row}: {error}") from None
            else:
                raise TypeError(f"{where}, row {row}: {value!r} is not a date")
    else:
        raise TypeError(f"{where}: a date column takes dates, not {values.dtype} values")
    _refuse_missing(np.isnat(out), nullable, where, column)
    return out


def _strings(values: np.ndarray, dtype: str, nullable: bool, column: str, where: str) -> np.ndarray:
    if values.dtype.kind not in "OUS":
        what = "text" if dtype != "category" else "text (a CSV category column without categories holds text)"
        raise TypeError(f"{where}: column {column!r} holds {what}, not {values.dtype} values")
    out = np.empty(len(values), dtype=object)
    missing = np.zeros(len(values), dtype=bool)
    for row, value in enumerate(values.tolist()):
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if _no_value(value):
            missing[row] = True
            out[row] = None
            continue
        if not isinstance(value, str):
            raise TypeError(f"{where}, row {row}: {value!r} is not text")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(f"{where}, row {row}: {value!r} is not valid Unicode") from None
        if dtype == "calendarPeriod" and not _period_exists(value):
            raise ValueError(f"{where}, row {row}: {value!r} is not a calendar period that exists (2024-01-15, "
                             "2024-W03, 2024-01, 2024-Q1 or 2024)")
        out[row] = str(value)
    _refuse_missing(missing, nullable, where, column)
    return out


def missing_of(values: np.ndarray) -> np.ndarray:
    """Where a normal-form array has no value."""
    if values.dtype.kind == "f":
        return np.isnan(values)
    if values.dtype.kind == "M":
        return np.isnat(values)
    if values.dtype.kind == "O":
        return np.array([value is None for value in values.tolist()], dtype=bool)
    return np.zeros(len(values), dtype=bool)
