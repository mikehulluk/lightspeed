"""Reading JSON text strictly (doc/seriessource.md, section 4.1): the one
reader of seriessource's documents, and of pfig's.

What it refuses, whichever format the document is: text that is not UTF-8,
a byte order mark, a key given twice in one object, `null`, NaN and
Infinity (and a number too large to be a finite float), an integer beyond
±(2^53 − 1), and a string holding a lone surrogate. Each format then has its
own rules for the values it is left with: a seriessource spec holds no
floats, a pfig document only finite ones.
"""

from __future__ import annotations

import json
import math
from typing import Any

from .errors import JsonError

MAX_INTEGER = 2**53 - 1  # the JSON integers every reader holds exactly


class _Pairs(list):  # type: ignore[type-arg]
    """An object's members as read, before their keys are checked."""


def read_json(data: bytes | str, where: str) -> Any:
    """The JSON value `data` holds, read strictly (see the module); JsonError
    naming `where` (a file, say) and the place in the document otherwise."""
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
    return _strict(value, "", where)


def _constant(where: str, name: str) -> Any:
    raise JsonError(where, "", f"holds {name}, which is not a JSON number: numbers are finite")


def _strict(value: Any, place: str, where: str) -> Any:
    if value is None:
        raise JsonError(where, place, "null is never a value: leave the field out")
    if isinstance(value, _Pairs):
        obj: dict[str, Any] = {}
        for key, item in value:
            inner = f"{place}.{key}" if place else key
            _text(key, inner, where)
            if key in obj:
                raise JsonError(where, inner, "is given twice in one object")
            obj[key] = _strict(item, inner, where)
        return obj
    if isinstance(value, list):
        return [_strict(item, f"{place}[{index}]", where) for index, item in enumerate(value)]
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


__all__ = ["MAX_INTEGER", "read_json"]
