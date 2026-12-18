"""Canonical JSON for hashing: RFC 8785 (JSON Canonicalization Scheme).

A spec holds no JSON floats (doc/seriessource.md, section 4.1), so this is
RFC 8785's object member order (by UTF-16 code units), no whitespace, and its
string escaping. A float raises rather than be written in a form another
implementation might not reproduce.
"""

from __future__ import annotations

import hashlib
from typing import Any

_ESCAPES = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def _string(text: str) -> str:
    out = ['"']
    for char in text:
        if char in _ESCAPES:
            out.append(_ESCAPES[char])
        elif ord(char) < 0x20:
            out.append(f"\\u{ord(char):04x}")
        else:
            out.append(char)
    out.append('"')
    return "".join(out)


def _write(value: Any, out: list[str]) -> None:
    if value is None:
        out.append("null")
    elif value is True:
        out.append("true")
    elif value is False:
        out.append("false")
    elif isinstance(value, int):
        # Beyond 2^53 a JSON number is not read back exactly everywhere, so a
        # spec writes such integers as strings (section 4.1).
        if abs(value) > 2**53 - 1:
            raise TypeError(f"{value} is beyond ±(2^53 − 1), which not every JSON reader holds exactly (section 4.1)")
        out.append(str(value))
    elif isinstance(value, float):
        raise TypeError("a spec holds no JSON floats; write the number as an integer or a decimal string")
    elif isinstance(value, str):
        out.append(_string(value))
    elif isinstance(value, (list, tuple)):
        out.append("[")
        for index, item in enumerate(value):
            if index:
                out.append(",")
            _write(item, out)
        out.append("]")
    elif isinstance(value, dict):
        for key in value:
            if not isinstance(key, str):
                raise TypeError(f"JSON object keys are strings, not {type(key).__name__}")
        out.append("{")
        for index, key in enumerate(sorted(value, key=lambda k: k.encode("utf-16-be"))):
            if index:
                out.append(",")
            out.append(_string(key))
            out.append(":")
            _write(value[key], out)
        out.append("}")
    else:
        raise TypeError(f"cannot write {type(value).__name__} as JSON")


def canonical(value: Any) -> bytes:
    """The RFC 8785 form of `value`, as UTF-8."""
    out: list[str] = []
    _write(value, out)
    try:
        return "".join(out).encode("utf-8")
    except UnicodeEncodeError as error:  # a lone surrogate is not text
        raise TypeError(f"a JSON string must be valid Unicode: {error}") from error


def digest(value: Any) -> str:
    """SHA-256 of the canonical form, as hex."""
    return hashlib.sha256(canonical(value)).hexdigest()
