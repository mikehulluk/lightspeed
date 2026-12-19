"""Reading the model's annotations: each field's JSON name, its type, and
whether the format requires it. Used by the codec and the rules alike."""

from __future__ import annotations

import dataclasses
import functools
import types
import typing
from dataclasses import dataclass
from typing import Annotated, Any, Union

from . import model


@dataclass(frozen=True)
class Field:
    name: str          # the Python name, snake_case
    json: str          # the format's name, camelCase
    hint: Any          # the annotation
    required: bool     # the format requires it (it is always written)


def camel(name: str) -> str:
    head, *rest = name.split("_")
    return head + "".join(part[:1].upper() + part[1:] for part in rest)


@functools.cache
def fields_of(cls: type) -> tuple[Field, ...]:
    hints = typing.get_type_hints(cls, include_extras=True)
    found = []
    for item in dataclasses.fields(cls):
        no_default = item.default is dataclasses.MISSING and item.default_factory is dataclasses.MISSING
        found.append(Field(item.name, camel(item.name), hints[item.name],
                           no_default or bool(item.metadata.get("required"))))
    return tuple(found)


@dataclass(frozen=True)
class Shape:
    """An annotation taken apart: `base` without `None` or `Annotated`, the
    rules it carries, and the members when `base` is a union."""

    base: Any
    rules: tuple[model.Rule, ...]
    members: tuple[Any, ...]


def _is_union(hint: Any) -> bool:
    return typing.get_origin(hint) in (Union, types.UnionType)


@functools.cache
def shape(hint: Any) -> Shape:
    if _is_union(hint):
        members = tuple(arg for arg in typing.get_args(hint) if arg is not type(None))
        hint = members[0] if len(members) == 1 else Union[members]  # noqa: UP007
    rules: tuple[model.Rule, ...] = ()
    if typing.get_origin(hint) is Annotated:
        rules = tuple(item for item in hint.__metadata__ if isinstance(item, model.Rule))
        hint = typing.get_args(hint)[0]
    members = tuple(typing.get_args(hint)) if _is_union(hint) else (hint,)
    return Shape(hint, rules, members)


def is_model(hint: Any) -> bool:
    return isinstance(hint, type) and issubclass(hint, model.Model)


def models(hint: Any) -> tuple[type, ...] | None:
    """The model classes `hint` takes, or None when it takes no objects."""
    members = shape(hint).members
    if all(is_model(member) for member in members):
        return members
    return None


def describe(classes: tuple[type, ...]) -> str:
    kinds = [cls.KIND for cls in classes]
    if kinds == [None]:
        return "an object"
    return "an object of kind " + ", ".join(repr(kind) for kind in kinds[:-1]) + \
        (" or " if len(kinds) > 1 else "") + repr(kinds[-1])
