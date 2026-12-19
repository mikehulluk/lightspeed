"""`spec.json`: the document as bytes, and back (doc/pfig-format.md, sections 1 and 3).

Reading is closed: an unknown field, kind or enumeration value, a `null`,
a key given twice or a number that is not finite is refused, with the place
it is. Writing is canonical: keys sorted, two-space indent, UTF-8 as it is
(not escaped), a final newline, and only the fields that were set; the same
document is always the same bytes.
"""

from __future__ import annotations

import json
import math
import typing
from typing import Any

from . import rules
from .errors import FormatError
from .model import FigurePackage
from .schema import describe, fields_of, models, shape

FORMAT_VERSION = 3
VERSION_FIELD = "limelightFigure"


def join(path: str, name: str) -> str:
    return f"{path}.{name}" if path else name


# --- reading --------------------------------------------------------------------------


def _no_repeats(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise FormatError("", f"the key {key!r} is given twice in one object")
        obj[key] = value
    return obj


def _no_constant(name: str) -> Any:
    raise FormatError("", f"{name} is not a JSON number: numbers are finite")


def loads(data: bytes | str) -> FigurePackage:
    """The figure package `data` (a `spec.json`) holds, every rule of the
    format checked; FormatError naming the place of the first that fails."""
    if isinstance(data, bytes):
        try:
            data = data.decode("utf-8")
        except UnicodeDecodeError as error:
            raise FormatError("", f"spec.json is not UTF-8: {error}") from None
    if not isinstance(data, str):
        raise TypeError(f"loads takes bytes or text, not {type(data).__name__}")
    if data.startswith("\ufeff"):
        raise FormatError("", "spec.json starts with a byte order mark; it is plain UTF-8")
    try:
        document = json.loads(data, object_pairs_hook=_no_repeats, parse_constant=_no_constant)
    except ValueError as error:
        raise FormatError("", f"spec.json is not JSON: {error}") from None
    if not isinstance(document, dict) or VERSION_FIELD not in document:
        raise FormatError("", f"not a figure package's document: it has no {VERSION_FIELD!r}")
    version = document[VERSION_FIELD]
    if type(version) is not int or version != FORMAT_VERSION:
        raise FormatError(VERSION_FIELD, f"format version {version!r}, made by another version of pfig; this one "
                                         f"reads version {FORMAT_VERSION} only: rebuild the package")
    package = _value(FigurePackage, document, "", skip={VERSION_FIELD})
    rules.validate(package)
    return package


def _value(hint: Any, value: Any, path: str, skip: frozenset[str] | set[str] = frozenset()) -> Any:
    if value is None:
        raise FormatError(path, "null is never a value: leave the field out")
    classes = models(hint)
    if classes is not None:
        if not isinstance(value, dict):
            raise FormatError(path, f"must be {describe(classes)}, not {_json_type(value)}")
        if classes[0].KIND is None:
            return _object(classes[0], value, path, skip)
        kinds = {cls.KIND: cls for cls in classes}
        if "kind" not in value:
            raise FormatError(path, f"must be {describe(classes)}: it has no 'kind'")
        kind = value["kind"]
        if not isinstance(kind, str) or kind not in kinds:
            raise FormatError(join(path, "kind"), f"{kind!r} is not one of {', '.join(map(repr, kinds))}")
        return _object(kinds[kind], value, path, skip)
    base = shape(hint).base
    if typing.get_origin(base) is tuple:
        if not isinstance(value, list):
            raise FormatError(path, f"must be a list, not {_json_type(value)}")
        args = typing.get_args(base)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_value(args[0], item, f"{path}[{index}]") for index, item in enumerate(value))
        if len(value) != len(args):
            raise FormatError(path, f"must be a list of {len(args)}, not of {len(value)}")
        return tuple(_value(arg, item, f"{path}[{index}]") for index, (arg, item) in enumerate(zip(args, value)))
    # A value of one JSON type, checked by the rules (rules.validate).
    return value


def _object(cls: type, obj: dict[str, Any], path: str, skip: frozenset[str] | set[str] = frozenset()) -> Any:
    known = {item.json: item for item in fields_of(cls)}
    for key in obj:
        if key in skip or (key == "kind" and cls.KIND is not None):
            continue
        if key not in known:
            what = f"a {cls.KIND!r}" if cls.KIND is not None else f"this object ({cls.__name__})"
            raise FormatError(join(path, key), f"is not a field of {what}")
    for item in known.values():
        if item.required and item.json not in obj:
            raise FormatError(join(path, item.json), "is missing: it is required")
    arguments = {item.name: _value(item.hint, obj[item.json], join(path, item.json))
                 for item in known.values() if item.json in obj}
    return cls(**arguments)


def _json_type(value: Any) -> str:
    if isinstance(value, bool):
        return "true or false"
    if isinstance(value, (int, float)):
        return f"the number {value!r}"
    if isinstance(value, str):
        return f"the text {value!r}"
    if isinstance(value, list):
        return "a list"
    return "an object"


# --- writing --------------------------------------------------------------------------


def dumps(package: FigurePackage) -> bytes:
    """`package` as the bytes of its `spec.json`, every rule of the format
    checked first (FormatError, naming the place)."""
    if not isinstance(package, FigurePackage):
        raise TypeError(f"dumps takes a pfig.FigurePackage, not {type(package).__name__}")
    rules.validate(package)
    document = _json(package)
    document[VERSION_FIELD] = FORMAT_VERSION
    text = json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
    return (text + "\n").encode("utf-8")


def _json(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_json(item) for item in value]
    if isinstance(value, float):
        assert math.isfinite(value)
        return float(value)
    if not hasattr(type(value), "KIND"):
        return value
    obj: dict[str, Any] = {} if value.KIND is None else {"kind": value.KIND}
    for item in fields_of(type(value)):
        field_value = getattr(value, item.name)
        if field_value is None or (field_value == () and not item.required):
            continue
        obj[item.json] = _json(field_value)
    return obj


__all__ = ["FORMAT_VERSION", "dumps", "loads"]
