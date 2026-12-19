"""The format's rules on a document, without its data (doc/pfig-format.md,
sections 1 to 12): each value's type and range, from the model's
annotations, then the rules between fields and objects. `validate` raises
FormatError naming the place of the first rule that fails."""

from __future__ import annotations

import dataclasses

import math
import typing
from typing import Any, Iterator

from . import model as m
from .errors import FormatError
from .schema import Field, describe, fields_of, is_model, models, shape

MAX_INTEGER = 2**53 - 1
# Frames are fractions of the figure; sums such as 0.1 + 0.9 are allowed their rounding.
_FRAME_SLACK = 1e-9


def join(path: str, name: str) -> str:
    """The place of field `name` of the object at `path` (section 1, Errors)."""
    return f"{path}.{name}" if path else name


def validate(obj: Any) -> None:
    """Every rule of the format that needs no data, for any object of the
    model: a whole `FigurePackage`, or a part of one (a `Panel`, a `Line`,
    an axis...), checked by itself, as far as it can be without the rest
    (the ids it names are checked in a package). FormatError for the first
    rule broken, its path from `obj`; TypeError for anything else, and for
    a numpy scalar anywhere in it (use a Python number)."""
    if not hasattr(type(obj), "KIND") or not dataclasses.is_dataclass(obj):
        raise TypeError(f"pfig.validate takes an object of pfig's model, not {type(obj).__name__}")
    _check_object(obj, "")
    if isinstance(obj, m.FigurePackage):
        _Document(obj).check()


# --- each value, by its annotation ------------------------------------------------------


def _check_object(obj: Any, path: str) -> None:
    for item in fields_of(type(obj)):
        _check_field(item, getattr(obj, item.name), join(path, item.json))
    rule = _OBJECT_RULES.get(type(obj))
    if rule is not None:
        rule(obj, path)


def _check_field(item: Field, value: Any, path: str) -> None:
    if value is None:
        if item.required:
            raise FormatError(path, "is missing: it is required")
        return
    _check_value(item.hint, value, path)


def _check_value(hint: Any, value: Any, path: str) -> None:
    _refuse_numpy(value, path)
    taken = shape(hint)
    classes = models(hint)
    if classes is not None:
        if not isinstance(value, classes):
            raise FormatError(path, f"must be {describe(classes)}, not {_python_type(value)}")
        _check_object(value, path)
    elif len(taken.members) > 1:
        failures = []
        for member in taken.members:
            try:
                _check_value(member, value, path)
                break
            except FormatError as error:
                failures.append(error.text)
        else:
            raise FormatError(path, " or ".join(failures))
    else:
        _check_one(taken.base, value, path)
    for rule in taken.rules:
        if not rule.test(value):
            raise FormatError(path, f"{_shown(value)} must be {rule.text}")


def _check_one(base: Any, value: Any, path: str) -> None:
    origin = typing.get_origin(base)
    if origin is typing.Literal:
        allowed = typing.get_args(base)
        if not isinstance(value, str) or value not in allowed:
            raise FormatError(path, f"{_shown(value)} is not one of {', '.join(map(repr, allowed))}")
    elif origin is tuple:
        if not isinstance(value, tuple):
            raise FormatError(path, f"must be a list, not {_python_type(value)}")
        args = typing.get_args(base)
        if len(args) == 2 and args[1] is Ellipsis:
            for index, item in enumerate(value):
                if item is None:
                    raise FormatError(f"{path}[{index}]", "null is never a value")
                _check_value(args[0], item, f"{path}[{index}]")
        else:
            if len(value) != len(args):
                raise FormatError(path, f"must be a list of {len(args)}, not of {len(value)}")
            for index, (arg, item) in enumerate(zip(args, value)):
                _check_value(arg, item, f"{path}[{index}]")
    elif base is str:
        if not isinstance(value, str):
            raise FormatError(path, f"must be text, not {_python_type(value)}")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise FormatError(path, "is not valid Unicode text (it holds a lone surrogate)") from None
    elif base is bool:
        if not isinstance(value, bool):
            raise FormatError(path, f"must be true or false, not {_python_type(value)}")
    elif base is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise FormatError(path, f"must be an integer, not {_python_type(value)}")
        if abs(value) > MAX_INTEGER:
            raise FormatError(path, f"{value} is outside ±(2^53 − 1)")
    elif base is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise FormatError(path, f"must be a number, not {_python_type(value)}")
        if isinstance(value, float) and not math.isfinite(value):
            raise FormatError(path, f"{value} is not a finite number")
        if isinstance(value, int) and abs(value) > MAX_INTEGER:
            raise FormatError(path, f"{value} is outside ±(2^53 − 1)")
    else:  # pragma: no cover - every annotation of the model is one of the above
        raise AssertionError(f"{path}: no check for {base!r}")


_PYTHON_OF_NUMPY = (("bool", "bool"), ("integer", "int"), ("floating", "float"), ("str_", "str"))


def _refuse_numpy(value: Any, path: str) -> None:
    """A numpy scalar (np.float64, np.float32, np.int64, np.bool_...) is
    refused, as TypeError naming its place: the model holds Python's own
    values, which are what JSON writes. np.float64 is a float, so this is
    checked by module, not by isinstance."""
    if type(value).__module__ != "numpy":
        return
    import sys

    numpy = sys.modules["numpy"]
    python = next((name for kind, name in _PYTHON_OF_NUMPY if isinstance(value, getattr(numpy, kind))), None)
    advice = f"use a Python {'number' if python in ('int', 'float') else 'value'}"
    if python is not None:
        advice += f", {python}(value)"
    where = f"{path}: " if path else ""
    raise TypeError(f"{where}{value!r} is a numpy {type(value).__name__}: pfig takes Python's own values; {advice}")


def _python_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true or false"
    if isinstance(value, (int, float)):
        return f"the number {value!r}"
    if isinstance(value, str):
        return f"the text {value!r}"
    if isinstance(value, (list, tuple)):
        return "a list"
    if is_model(type(value)):
        return f"a {type(value).KIND!r}" if type(value).KIND else f"a {type(value).__name__}"
    return f"a {type(value).__name__}"


def _shown(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


# --- each object on its own ---------------------------------------------------------------


def _number_range(r: m.NumberRange, path: str) -> None:
    if r.lower > r.upper:
        raise FormatError(path, f"lower {r.lower!r} is greater than upper {r.upper!r}")


def _time_range(r: m.TimeRange, path: str) -> None:
    if m.time_ns(r.start) > m.time_ns(r.end):
        raise FormatError(path, f"start {r.start} is after end {r.end}")


def _discrete_parameter(p: m.DiscreteParameter, path: str) -> None:
    values = [option.value for option in p.options]
    for index, value in enumerate(values):
        if value in values[:index]:
            raise FormatError(f"{path}.options[{index}].value", f"{value!r} is an option already")
    if p.default not in values:
        raise FormatError(join(path, "default"), f"{p.default!r} is not one of the options' values")


def _bounded_parameter(p: m.IntegerParameter | m.FloatParameter, path: str) -> None:
    if p.min > p.max:
        raise FormatError(join(path, "min"), f"{p.min!r} is greater than max {p.max!r}")
    if not p.min <= p.default <= p.max:
        raise FormatError(join(path, "default"), f"{p.default!r} is outside min..max ({p.min!r}..{p.max!r})")


def _line(a: m.Line, path: str) -> None:
    if a.line_style == "none" and a.marker is None:
        raise FormatError(join(path, "lineStyle"), "'none' draws markers alone, and there is no marker: it would "
                                                   "draw nothing")


def _scatter(a: m.Scatter, path: str) -> None:
    if a.color is not None and a.color_by is not None:
        raise FormatError(join(path, "color"), "is refused with colorBy, which colours each point")
    if a.size is not None and a.size_by is not None:
        raise FormatError(join(path, "size"), "is refused with sizeBy, which sizes each point")
    if a.colorbar is not None and a.color_by is None:
        raise FormatError(join(path, "colorbar"), "is only with colorBy")
    if a.color_label is not None and (a.color_by is None or a.colorbar is False):
        raise FormatError(join(path, "colorLabel"), "labels the colour bar: it needs colorBy, and colorbar true")


def _image(a: m.Image, path: str) -> None:
    if a.vmin is not None and a.vmax is not None and not a.vmin < a.vmax:
        raise FormatError(join(path, "vmin"), f"{a.vmin!r} must be less than vmax {a.vmax!r}")
    if a.scale == "log" and (a.vmin is None or a.vmin <= 0):
        raise FormatError(join(path, "vmin"), "a log scale needs vmin, greater than 0"
                          if a.vmin is None else f"{a.vmin!r}: a log scale needs vmin greater than 0")
    if a.color_label is not None and a.colorbar is False:
        raise FormatError(join(path, "colorLabel"), "labels the colour bar, and colorbar is false")


def _rect(d: m.Rect, path: str) -> None:
    for name, r in (("xRange", d.x_range), ("yRange", d.y_range)):
        equal = r.lower == r.upper if isinstance(r, m.NumberRange) else m.time_ns(r.start) == m.time_ns(r.end)
        if equal:
            raise FormatError(join(path, name), "has equal bounds: a box needs a width and a height")


def _frame(f: m.Frame, path: str) -> None:
    if f.left + f.width > 1 + _FRAME_SLACK:
        raise FormatError(join(path, "width"), f"left + width is {f.left + f.width!r}, past the figure's right")
    if f.bottom + f.height > 1 + _FRAME_SLACK:
        raise FormatError(join(path, "height"), f"bottom + height is {f.bottom + f.height!r}, past the figure's top")


def _panel(p: m.Panel, path: str) -> None:
    if p.height is not None and p.frame is not None:
        raise FormatError(join(path, "height"), "is refused with frame: a framed panel leaves the stack")


def _column_format(c: m.ColumnFormat, path: str) -> None:
    if c.format is not None:
        try:
            format(0.0, c.format)
        except (ValueError, TypeError) as error:
            raise FormatError(join(path, "format"), f"{c.format!r} is not a Python format spec for a number: "
                                                    f"{error}") from None


def _table(t: m.Table, path: str) -> None:
    seen: list[str] = []
    for index, column_format in enumerate(t.column_formats):
        where = f"{path}.columnFormats[{index}].column"
        if column_format.column in seen:
            raise FormatError(where, f"{column_format.column!r} is formatted already")
        if t.columns is not None and column_format.column not in t.columns:
            raise FormatError(where, f"{column_format.column!r} is not one of the table's columns")
        seen.append(column_format.column)


def _map_limits(limits: m.MapLimits, path: str) -> None:
    if limits.longitude_lower > limits.longitude_upper:
        raise FormatError(join(path, "longitudeLower"), "is greater than longitudeUpper")
    if limits.latitude_lower > limits.latitude_upper:
        raise FormatError(join(path, "latitudeLower"), "is greater than latitudeUpper")


def _figure(f: m.Figure, path: str) -> None:
    given = [name for name, value in (("panels", f.panels), ("table", f.table), ("map", f.map)) if value]
    if len(given) != 1:
        raise FormatError(path, "a figure is one thing: panels (one or more), a table or a map, " +
                          ("and has none of them" if not given else f"not {' and '.join(given)}"))


def _map(map_: m.Map, path: str) -> None:
    if not (map_.layers or map_.points):
        raise FormatError(join(path, "points"), "a map draws at least one layer or set of points")


_OBJECT_RULES: dict[type, Any] = {
    m.NumberRange: _number_range, m.TimeRange: _time_range, m.DiscreteParameter: _discrete_parameter,
    m.IntegerParameter: _bounded_parameter, m.FloatParameter: _bounded_parameter, m.Line: _line,
    m.Scatter: _scatter, m.Image: _image, m.Rect: _rect, m.Frame: _frame, m.Panel: _panel,
    m.ColumnFormat: _column_format, m.Table: _table, m.MapLimits: _map_limits, m.Map: _map,
    m.Figure: _figure,
}


# --- between objects ------------------------------------------------------------------------


def _share_key(axis: m.Axis) -> tuple[Any, ...]:
    """What every axis of one share group has the same: its kind, its kind's
    own fields, and which way it runs (axes panned together run one way)."""
    if isinstance(axis, m.ContinuousAxis):
        return ("continuous", axis.unit, axis.scale or "linear", bool(axis.inverted))
    if isinstance(axis, m.TimeAxis):
        return ("time", axis.calendar or "instant", bool(axis.inverted))
    return ("discrete", axis.categories, bool(axis.inverted))


class _Document:
    def __init__(self, package: m.FigurePackage) -> None:
        self.package = package
        self.datasets = {dataset.id for dataset in package.datasets}
        self.parameters = {parameter.id: parameter for parameter in package.parameters}
        self.panels = {panel.id: panel for panel in package.figure.panels}
        self.used: set[str] = set()

    def check(self) -> None:
        package = self.package
        self._unique("datasets", [d.id for d in package.datasets], "dataset")
        self._unique("parameters", [p.id for p in package.parameters], "parameter")
        self._unique("figure.panels", [p.id for p in package.figure.panels], "panel")
        self._unique("views", [v.id for v in package.views], "view")
        self._share_groups()
        for index, panel in enumerate(package.figure.panels):
            self._panel(panel, f"figure.panels[{index}]")
        if package.figure.table is not None:
            self._data(package.figure.table.data, "figure.table.data")
        if package.figure.map is not None:
            for number, points in enumerate(package.figure.map.points):
                self._data(points.data, f"figure.map.points[{number}].data")
        for index, form in enumerate(package.figure.forms):
            for number, control in enumerate(form.controls):
                self._control(control, f"figure.forms[{index}].controls[{number}]")
        for index, view in enumerate(package.views):
            for number, action in enumerate(view.actions):
                self._action(action, f"views[{index}].actions[{number}]")
        for index, parameter in enumerate(package.parameters):
            if parameter.id not in self.used:
                raise FormatError(f"parameters[{index}]", f"{parameter.id!r} is set by no control and read by no "
                                                          "visibleWhen: list only the parameters the figure uses")

    def _unique(self, path: str, ids: list[str], what: str) -> None:
        for index, item in enumerate(ids):
            if item in ids[:index]:
                raise FormatError(f"{path}[{index}].id", f"{item!r}: there is a {what} of this id already")

    def _data(self, data: str, path: str) -> None:
        if data not in self.datasets:
            raise FormatError(path, f"{data!r} is not one of the package's datasets")

    def _share_groups(self) -> None:
        groups: dict[str, tuple[tuple[Any, ...], str]] = {}
        for index, panel in enumerate(self.package.figure.panels):
            for name in ("x", "y"):
                axis = getattr(panel, name)
                where = f"figure.panels[{index}].{name}"
                # An x axis without a group is linked to every other: one group.
                group = axis.share_group if axis.share_group is not None else (None if name == "y" else "")
                if group is None:
                    continue
                key = _share_key(axis)
                first = groups.setdefault(group, (key, where))
                if first[0] != key:
                    said = f"shareGroup {group!r}" if group else "no shareGroup, which links it to every x axis " \
                                                                 "without one"
                    raise FormatError(where, f"has {said}, but is not the same kind of axis as {first[1]} (kind, "
                                             "unit, scale, calendar, categories and inverted must be equal)")

    def _panel(self, panel: m.Panel, path: str) -> None:
        x, y = panel.x.KIND, panel.y.KIND
        for name, axis in (("x", panel.x), ("y", panel.y)):
            self._limits(axis, axis.limits if not isinstance(axis, m.DiscreteAxis) else None, join(path, f"{name}.limits"))
        for index, artist in enumerate(panel.artists):
            where = f"{path}.artists[{index}]"
            self._data(artist.data, join(where, "data"))
            allowed = {m.Line: ("xy", "line"), m.Scatter: ("xy", "scatter"), m.Stem: ("x", "stem"),
                       m.TimeSeries: ("", "timeSeries"), m.Image: ("", "image")}[type(artist)]
            for name, kind in (("x", x), ("y", y)):
                if kind == "discrete" and name not in allowed[0]:
                    raise FormatError(where, f"a {allowed[1]} artist cannot use a discrete {name} axis")
            if artist.visible_when is not None:
                self._visible_when(artist.visible_when, join(where, "visibleWhen"))
        for index, decoration in enumerate(panel.decorations):
            self._decoration(decoration, panel, f"{path}.decorations[{index}]")

    def _limits(self, axis: m.Axis, limits: m.Range | None, path: str) -> None:
        if limits is None:
            return
        if not _fits(limits, axis):
            raise FormatError(path, f"a {limits.KIND} range does not fit a {axis.KIND} axis"
                              + ("; a discrete axis takes no ranges" if isinstance(axis, m.DiscreteAxis) else ""))
        if isinstance(axis, m.ContinuousAxis) and axis.scale == "log" and limits.lower <= 0:  # type: ignore[union-attr]
            raise FormatError(path, "is on a log axis, where every limit is greater than 0")

    def _decoration(self, decoration: m.Decoration, panel: m.Panel, path: str) -> None:
        if isinstance(decoration, m.XSpan):
            self._on_axis(decoration.range, panel.x, join(path, "range"))
        elif isinstance(decoration, m.YSpan):
            self._on_axis(decoration.range, panel.y, join(path, "range"))
        elif isinstance(decoration, m.Rect):
            self._on_axis(decoration.x_range, panel.x, join(path, "xRange"))
            self._on_axis(decoration.y_range, panel.y, join(path, "yRange"))
        elif not (isinstance(panel.x, m.ContinuousAxis) and isinstance(panel.y, m.ContinuousAxis)):
            raise FormatError(path, "an arrow is only on a panel whose x and y axes are both continuous")

    def _on_axis(self, r: m.Range, axis: m.Axis, path: str) -> None:
        if not _fits(r, axis):
            raise FormatError(path, f"a {r.KIND} range does not fit the panel's {axis.KIND} axis"
                              + ("; a discrete axis takes no ranges" if isinstance(axis, m.DiscreteAxis) else ""))

    def _visible_when(self, condition: m.VisibleWhen, path: str) -> None:
        parameter = self._parameter(condition.parameter, join(path, "parameter"))
        where = join(path, "equals")
        if isinstance(parameter, m.FloatParameter):
            raise FormatError(join(path, "parameter"), f"{parameter.id!r} is a float parameter: equality of floats "
                                                       "is not a condition")
        if isinstance(parameter, m.DiscreteParameter):
            values = [option.value for option in parameter.options]
            if not isinstance(condition.equals, str) or condition.equals not in values:
                raise FormatError(where, f"{condition.equals!r} is not one of {parameter.id!r}'s option values "
                                         f"({', '.join(map(repr, values))})")
        else:
            if isinstance(condition.equals, str):
                raise FormatError(where, f"{parameter.id!r} is an integer parameter: equals is an integer")
            if not parameter.min <= condition.equals <= parameter.max:
                raise FormatError(where, f"{condition.equals!r} is outside {parameter.id!r}'s range "
                                         f"({parameter.min}..{parameter.max})")

    def _control(self, control: m.Control, path: str) -> None:
        parameter = self._parameter(control.parameter, join(path, "parameter"))
        sets = (m.DiscreteParameter,) if isinstance(control, m.Dropdown) else (m.IntegerParameter, m.FloatParameter)
        if not isinstance(parameter, sets):
            raise FormatError(join(path, "parameter"), f"a {control.KIND} sets "
                              + ("a discrete parameter" if isinstance(control, m.Dropdown)
                                 else "an integer or float parameter") + f", and {parameter.id!r} is {parameter.KIND}")

    def _parameter(self, parameter_id: str, path: str) -> m.Parameter:
        parameter = self.parameters.get(parameter_id)
        if parameter is None:
            raise FormatError(path, f"{parameter_id!r} is not one of the package's parameters")
        self.used.add(parameter_id)
        return parameter

    def _action(self, action: m.Action, path: str) -> None:
        panel = self.panels.get(action.panel)
        if panel is None:
            raise FormatError(join(path, "panel"), f"{action.panel!r} is not one of the figure's panels")
        if isinstance(action, m.SetLimits):
            self._limits(getattr(panel, action.axis), action.range, join(path, "range"))
        else:
            self._decoration(action.decoration, panel, join(path, "decoration"))


def _fits(r: m.Range, axis: m.Axis) -> bool:
    return (isinstance(r, m.NumberRange) and isinstance(axis, m.ContinuousAxis)) or \
        (isinstance(r, m.TimeRange) and isinstance(axis, m.TimeAxis))


def artists(package: m.FigurePackage) -> Iterator[tuple[str, m.Panel, m.Artist]]:
    """(path, panel, artist) for every artist of the figure."""
    for index, panel in enumerate(package.figure.panels):
        for number, artist in enumerate(panel.artists):
            yield f"figure.panels[{index}].artists[{number}]", panel, artist


__all__ = ["validate"]
