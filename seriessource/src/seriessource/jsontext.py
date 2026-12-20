"""Reading and writing JSON text strictly (doc/seriessource.md, section
4.1): the one reader and the one writer of seriessource's documents, and of
figo's.

What it refuses, whichever format the document is: text that is not UTF-8,
a byte order mark, a key given twice in one object, `null`, NaN and
Infinity (and a number too large to be a finite float), an integer beyond
±(2^53 − 1), and a string holding a lone surrogate. Each format then has its
own rules for the values it is left with: a seriessource spec holds no
floats, a figo document only finite ones.

`write_json` writes only what `read_json` reads back as the same value, and
one value always as the same bytes: keys sorted, a two-space indent, UTF-8
(not escaped), a final newline, and a float in Python's shortest form that
reads back exactly, a whole one within ±(2^53 − 1) as an integer (`2.0` is
`2`).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

from .errors import JsonError, SpecError

MAX_INTEGER = 2**53 - 1  # the JSON integers every reader holds exactly


class _Pairs(list):  # type: ignore[type-arg]
    """An object's members as read, before their keys are checked."""


def read_json(data: bytes | str, where: str, *, null: bool = False) -> Any:
    """The JSON value `data` holds, read strictly (see the module); JsonError
    naming `where` (a file, say) and the place in the document otherwise.
    `null=True` reads `null` as None, for a format that has it (GeoJSON);
    every other rule holds."""
    if isinstance(data, bytes):
        try:
            data = data.decode("utf-8")
        except UnicodeDecodeError as error:
            raise JsonError(where, "", f"is not UTF-8: {error}") from None
    if not isinstance(data, str):
        raise TypeError(f"read_json takes bytes or text, not {type(data).__name__}")
    if data.startswith("\ufeff"):
        raise JsonError(where, "", "starts with a byte order mark; it is plain UTF-8")
    try:
        value = json.loads(data, object_pairs_hook=_Pairs, parse_constant=lambda name: _constant(where, name))
    except JsonError:
        raise
    except ValueError as error:
        raise JsonError(where, "", f"is not JSON: {error}") from None
    return _strict(value, "", where, null)


def write_json(value: Any) -> bytes:
    """`value` (dicts with text keys, lists or tuples, text, booleans,
    integers and finite floats) as JSON bytes, in the one form described in
    the module: what `read_json` reads back as the same value. ValueError
    for what it refuses (None, NaN or infinity, an integer beyond
    ±(2^53 − 1), a lone surrogate); TypeError for anything that is not
    JSON."""
    text = json.dumps(_writable(value, ""), sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
    return (text + "\n").encode("utf-8")


def _writable(value: Any, place: str) -> Any:
    where = f" at {place}" if place else ""
    if value is None:
        raise ValueError(f"null is never written{where}: leave the field out")
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        if abs(value) > MAX_INTEGER:
            raise ValueError(f"{value}{where} is outside ±(2^53 − 1), which not every JSON reader holds exactly")
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{value}{where} is not a finite number")
        return int(value) if value.is_integer() and abs(value) <= MAX_INTEGER else float(value)
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(f"{value!r}{where} is not valid Unicode text (it holds a lone surrogate)") from None
        return str(value)
    if isinstance(value, Mapping):
        obj = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"a JSON object's keys are text, not {key!r}{where}")
            inner = f"{place}.{key}" if place else key
            obj[_writable(key, inner)] = _writable(item, inner)
        return obj
    if isinstance(value, (list, tuple)):
        return [_writable(item, f"{place}[{index}]") for index, item in enumerate(value)]
    raise TypeError(f"{type(value).__name__}{where} is not JSON")


def _constant(where: str, name: str) -> Any:
    raise JsonError(where, "", f"holds {name}, which is not a JSON number: numbers are finite")


def _strict(value: Any, place: str, where: str, null: bool) -> Any:
    if value is None:
        if null:
            return None
        raise JsonError(where, place, "null is never a value: leave the field out")
    if isinstance(value, _Pairs):
        obj: dict[str, Any] = {}
        for key, item in value:
            inner = f"{place}.{key}" if place else key
            _text(key, inner, where)
            if key in obj:
                raise JsonError(where, inner, "is given twice in one object")
            obj[key] = _strict(item, inner, where, null)
        return obj
    if isinstance(value, list):
        return [_strict(item, f"{place}[{index}]", where, null) for index, item in enumerate(value)]
    if isinstance(value, str):
        _text(value, place, where)
    elif isinstance(value, bool):
        pass
    elif isinstance(value, int):
        if abs(value) > MAX_INTEGER:
            raise JsonError(where, place, f"{value} is outside ±(2^53 − 1), which not every JSON reader holds "
                                          "exactly")
    elif isinstance(value, float) and not math.isfinite(value):
        raise JsonError(where, place, "is not a finite number")
    return value


def _text(text: str, place: str, where: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise JsonError(where, place, "is not valid Unicode text (it holds a lone surrogate)") from None


# --- the fields of a JSON object, as from_json reads them ----------------------------------


def _expect_object(obj: Any, where: str, allowed: set[str]) -> None:
    """`obj` is a JSON object of the fields `allowed`, none of them null (a
    field is given, or left out: section 4.1)."""
    if not isinstance(obj, dict):
        raise SpecError(f"{where} is a JSON object")
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise SpecError(f"{where} has no field {', '.join(repr(name) for name in unknown)}")
    nulls = sorted(name for name, value in obj.items() if value is None)
    if nulls:
        raise SpecError(f"{where}: {', '.join(repr(name) for name in nulls)} is null; null is never a value: leave "
                        "the field out")


def _required(obj: dict[str, Any], name: str, kind: type, where: str) -> Any:
    if name not in obj:
        raise SpecError(f"{where}: missing {name!r}")
    return _typed(obj[name], name, kind, where)


def _optional(obj: dict[str, Any], name: str, kind: type, where: str) -> Any:
    return _typed(obj[name], name, kind, where) if name in obj else None


def _typed(value: Any, name: str, kind: type, where: str) -> Any:
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise SpecError(f"{where}: {name!r} must be a {kind.__name__}")
    if kind is int:
        _safe(value, f"{where}: {name!r}")
    return value


def _safe(value: int, where: str) -> int:
    if abs(value) > MAX_INTEGER:
        raise SpecError(f"{where}: {value} is beyond ±(2^53 − 1), which not every JSON reader holds exactly")
    return value


def _text_ok(text: str, where: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise SpecError(f"{where}: {text!r} is not valid Unicode (it holds a lone surrogate)") from None


def _all_safe(value: Any, where: str) -> None:
    """A JSON form a spec may hold (section 4.1): every integer within
    ±(2^53 − 1), no floats, every string valid Unicode, nothing that is not
    JSON."""
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, int):
        _safe(value, where)
    elif isinstance(value, float):
        raise SpecError(f"{where}: {value!r} is a JSON float; a spec holds none: write it as a whole number or as "
                        "text, such as \"1.5\"")
    elif isinstance(value, str):
        _text_ok(value, where)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise SpecError(f"{where}: a JSON object's keys are text, not {key!r}")
            _text_ok(key, where)
            _all_safe(item, where)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _all_safe(item, where)
    else:
        raise SpecError(f"{where}: {type(value).__name__} is not JSON")


__all__ = ["MAX_INTEGER", "read_json", "write_json"]
