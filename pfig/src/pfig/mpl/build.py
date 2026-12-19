"""Building pfig's model in Python: what capture records into, and what a
figure script says beside it.

- Control parameters (`ControlParameter`): a value the reader sets with a
  control. `parameter.when(value)` is an artist's `visible_when=`, and
  `.dropdown()` and `.slider()` a `pfig.Form`'s controls; each carries its
  parameter, which `lowered` collects.
- Decorations: `vline`, `hline`, `vspan`, `hspan`, `shade` and `arrow`,
  pfig's `XSpan`, `YSpan`, `Rect` and `Arrow`, bounds as numbers or ISO
  dates.
- Views (`ViewBuilder`): a zoom, a shaded region or a reference line,
  layered over a figure's panels; `build` gives pfig's `View`.
- `FigureParts`, a figure ready to write, and `figure_document`, its
  document (`pfig.FigurePackage`).
"""

from __future__ import annotations

import builtins
import dataclasses
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping, Sequence

import pfig

from ._values import axis_range, ordered, plain
from .data import Dataset


# --- control parameters ----------------------------------------------------------


@dataclass(frozen=True)
class TextOption:
    value: str
    label: str


@dataclass(frozen=True)
class ControlParameterDataType:
    """What a control parameter holds: one of its options (`discrete`), or a
    number from `min` to `max` (`integer`, `float`)."""

    kind: str
    default: Any = None
    min: Any = None
    max: Any = None
    options: tuple[TextOption, ...] = ()

    @property
    def effective_default(self) -> Any:
        """The value the parameter starts at: its default, else a discrete one's first option."""
        if self.default is not None:
            return self.default
        return self.options[0].value if self.options else None


@dataclass(frozen=True)
class ControlParameter:
    """A value the reader sets with a control, shared by every figure that uses it.

    Made with `discrete`, `integer` or `float`, and checked as it is made
    (ValueError); `build` gives pfig's model of it, which a figure's document
    lists. What it makes - `when(value)` for an artist's `visible_when=`,
    `dropdown()` and `slider()` for a `pfig.Form`'s controls - carry it, so a
    figure that uses them brings the parameter with it.
    """

    id: str
    label: str
    data_type: ControlParameterDataType

    def __post_init__(self) -> None:
        kind = self.data_type.kind
        if kind == "discrete":
            values = [option.value for option in self.data_type.options]
            if not values:
                raise ValueError(f"Discrete control parameter {self.id!r} must declare at least one option")
            repeated = sorted({value for value in values if values.count(value) > 1})
            if repeated:
                raise ValueError(f"Discrete control parameter {self.id!r} repeats option value {repeated[0]!r}")
            default = self.data_type.default
            if default is not None and default not in values:
                raise ValueError(f"Discrete control parameter {self.id!r} default {default!r} is not an option")
            return
        if kind not in ("integer", "float"):
            raise ValueError(f"ControlParameter {self.id!r} is discrete, integer or float, not {kind!r}")
        default, minimum, maximum = self.data_type.default, self.data_type.min, self.data_type.max
        if None in (default, minimum, maximum):
            raise ValueError(f"ControlParameter {self.id!r} needs a default, a min and a max: a slider steps "
                             "between them")
        if minimum > maximum:
            raise ValueError(f"ControlParameter {self.id!r} min {minimum!r} is greater than max {maximum!r}")
        if not minimum <= default <= maximum:
            raise ValueError(f"ControlParameter {self.id!r} default {default!r} is outside min..max "
                             f"({minimum!r}..{maximum!r})")

    @classmethod
    def discrete(
        cls, *, id: str, label: str, options: Sequence["TextOption | tuple[str, str]"], default: str | None = None
    ) -> "ControlParameter":
        """A dropdown's parameter, made once: declare it once, in a
        module the figure scripts and the report both import."""
        normalized = tuple(
            option if isinstance(option, TextOption) else TextOption(value=option[0], label=option[1]) for option in options
        )
        return cls(id=id, label=label, data_type=ControlParameterDataType("discrete", default=default, options=normalized))

    @classmethod
    def integer(cls, *, id: str, label: str, default: int, min: int, max: int) -> "ControlParameter":
        """A slider's parameter: a whole number from `min` to `max`."""
        return cls(id=id, label=label, data_type=ControlParameterDataType("integer", default=default, min=min, max=max))

    @classmethod
    def float(cls, *, id: str, label: str, default: float, min: float, max: float) -> "ControlParameter":
        """A slider's parameter: a number from `min` to `max`."""
        return cls(id=id, label=label, data_type=ControlParameterDataType(
            "float", default=builtins.float(default), min=builtins.float(min), max=builtins.float(max)))

    def build(self) -> pfig.Parameter:
        """The parameter as pfig's model: every field said (a discrete one's
        default, when it gives none, is its first option, as the viewer
        starts it)."""
        data_type = self.data_type
        if data_type.kind == "discrete":
            return pfig.DiscreteParameter(
                id=self.id, label=self.label, default=data_type.effective_default,
                options=[pfig.Option(value=option.value, label=option.label) for option in data_type.options])
        model = pfig.IntegerParameter if data_type.kind == "integer" else pfig.FloatParameter
        return model(id=self.id, label=self.label, default=data_type.default, min=data_type.min, max=data_type.max)

    def dropdown(self, *, label: str | None = None) -> "ParameterDropdown":
        """A dropdown that sets this parameter, for a `pfig.Form`'s controls."""
        return ParameterDropdown(parameter=self, label=label)

    def slider(self, *, label: str | None = None) -> "ParameterSlider":
        """A slider that sets this parameter, for a `pfig.Form`'s controls."""
        return ParameterSlider(parameter=self, label=label)

    def when(self, value: str) -> "ParameterMatch":
        """What an artist's `visible_when=` takes: shown while this parameter is `value`."""
        options = [option.value for option in self.data_type.options]
        if options and value not in options:
            raise ValueError(f"{value!r} is not an option of control parameter {self.id!r}: {', '.join(options)}")
        return ParameterMatch(parameter=self, value=value)


@dataclass(frozen=True)
class ParameterMatch:
    """`parameter.when(value)`: pfig's `VisibleWhen`, carrying the parameter."""

    parameter: ControlParameter
    value: str

    def build(self) -> pfig.VisibleWhen:
        return pfig.VisibleWhen(parameter=self.parameter.id, equals=self.value)


@dataclass(frozen=True)
class ParameterDropdown:
    """`parameter.dropdown()`: pfig's `Dropdown`, carrying the parameter."""

    parameter: ControlParameter
    label: str | None = None

    def build(self) -> pfig.Dropdown:
        return pfig.Dropdown(parameter=self.parameter.id, label=self.label)


@dataclass(frozen=True)
class ParameterSlider:
    """`parameter.slider()`: pfig's `Slider`, carrying the parameter."""

    parameter: ControlParameter
    label: str | None = None

    def build(self) -> pfig.Slider:
        return pfig.Slider(parameter=self.parameter.id, label=self.label)


_CARRIERS = (ParameterMatch, ParameterDropdown, ParameterSlider)


def lowered(value: Any, parameters: dict[str, ControlParameter]) -> Any:
    """`value` - pfig's model, or a list of it - with each `parameter.when()`,
    `.dropdown()` and `.slider()` in it made pfig's own, and the parameters
    they carry put in `parameters`, by id (ValueError for two different
    parameters of one id); a numpy number in it is made Python's, which
    pfig writes."""
    if isinstance(value, _CARRIERS):
        known = parameters.setdefault(value.parameter.id, value.parameter)
        if known.build() != value.parameter.build():
            raise ValueError(f"two different control parameters are both called {value.parameter.id!r}")
        return value.build()
    if isinstance(value, (list, tuple)):
        items = [lowered(item, parameters) for item in value]
        return tuple(items) if any(new is not old for new, old in zip(items, value)) else value
    if type(value).__module__ == "numpy":
        return plain(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type) and hasattr(type(value), "KIND"):
        changes = {}
        for item in dataclasses.fields(value):
            current = getattr(value, item.name)
            new = lowered(current, parameters)
            if new is not current:
                changes[item.name] = new
        return replace(value, **changes) if changes else value
    return value


# --- decorations ---------------------------------------------------------------
#
# What a panel shows besides its artists, as pfig's model: the same helpers
# make a panel's own (`Panel(decorations=[...])`) and a view's (`fig.view(...)
# .vline(...)`). A bound is a number, or an ISO date ("2024-03-01") or
# instant on a time axis.


def vline(x: float | str, *, label: str | None = None, color: str | None = None, alpha: float | None = None,
          line_width: float | None = None) -> pfig.XSpan:
    """A vertical line at `x`."""
    return vspan(x, x, label=label, color=color, alpha=alpha, line_width=line_width)


def hline(y: float | str, *, label: str | None = None, color: str | None = None, alpha: float | None = None,
          line_width: float | None = None) -> pfig.YSpan:
    """A horizontal line at `y`."""
    return hspan(y, y, label=label, color=color, alpha=alpha, line_width=line_width)


def vspan(lower: float | str, upper: float | str, *, label: str | None = None, color: str | None = None,
          alpha: float | None = None, line_width: float | None = None) -> pfig.XSpan:
    """A band over the panel's full height, between two x values (a line when they are equal)."""
    return pfig.XSpan(range=axis_range("x", lower, upper), label=label, color=color, alpha=plain(alpha),
                      line_width=plain(line_width))


def hspan(lower: float | str, upper: float | str, *, label: str | None = None, color: str | None = None,
          alpha: float | None = None, line_width: float | None = None) -> pfig.YSpan:
    """A band across the panel's full width, between two y values (a line when they are equal)."""
    return pfig.YSpan(range=axis_range("y", lower, upper), label=label, color=color, alpha=plain(alpha),
                      line_width=plain(line_width))


def shade(*, x: tuple[float | str, float | str], y: tuple[float | str, float | str], label: str | None = None,
          color: str | None = None, alpha: float | None = None) -> pfig.Rect:
    """A shaded box from `x[0]` to `x[1]` and `y[0]` to `y[1]`, drawn over the
    data without changing the axes' limits."""
    return pfig.Rect(x_range=axis_range("x", *x), y_range=axis_range("y", *y), label=label, color=color,
                     alpha=plain(alpha))


def arrow(start: tuple[float, float], end: tuple[float, float] | None = None, *, label: str | None = None,
          color: str | None = None, label_offset: tuple[float, float] | None = None,
          label_at: str | None = None) -> pfig.Arrow:
    """An arrow from `start` to `end`, in data coordinates; with no `end`, a
    labelled point. Its label is at the start, or halfway along with
    `label_at="middle"`."""

    def point(value: tuple[float, float]) -> tuple[float, float]:
        return (plain(value[0]), plain(value[1]))

    return pfig.Arrow(start=point(start), end=point(end if end is not None else start), label=label, color=color,
                      label_at=label_at, label_offset=None if label_offset is None else point(label_offset))


class ViewBuilder:
    """One view of a figure - a zoom, a shaded region, a reference line -
    layered over the figure's own panels; `build` gives pfig's `View`.

    `fig.view("id")` makes one and registers it on its figure, which then
    carries it into a figure package (`fig.write_pfig`) or a report
    (limelight's `project.add_figure`, whose story places it as
    `@figure(id)`). A view of a figure added from a package is made as
    `ViewBuilder(figure_id, "id")` and added to the report on its own.

    Each method adds to the view and returns it, so a view reads as one
    expression:

        fig.view("trace-zoom").xlim(1.5, 2.2).hline(1.0, label="1.0 s", line_width=0.9)

    `panel=` is the panel each acts on: its number, from 1 (the first, by
    default), or its id.
    """

    def __init__(self, figure_id: str, id: str) -> None:
        if not isinstance(id, str) or not id:
            raise TypeError(f"a view has an id, which the story names: view('id'), not {id!r}")
        self.figure_id = figure_id
        self.id = id
        # Each action, with the panel (number or id) it is for.
        self._actions: list[tuple[int | str, str, Any]] = []
        self._x_window: tuple[float, float] | None = None

    def build(self, panel_ids: Sequence[str]) -> pfig.View:
        """The view as pfig's model, its panels named by `panel_ids`, the figure's in order."""

        def panel_id(panel: int | str) -> str:
            if isinstance(panel, str):
                return panel
            if not 1 <= panel <= len(panel_ids):
                raise ValueError(f"view {self.id!r}: figure {self.figure_id!r} has no panel {panel} "
                                 f"(it has {len(panel_ids)})")
            return panel_ids[panel - 1]

        actions = [pfig.SetLimits(panel=panel_id(panel), axis=kind, range=model) if kind in ("x", "y")
                   else pfig.AddDecoration(panel=panel_id(panel), decoration=model)
                   for panel, kind, model in self._actions]
        return pfig.View(id=self.id, actions=actions)

    def _add(self, panel: int | str, kind: str, model: Any) -> "ViewBuilder":
        if isinstance(panel, bool) or not isinstance(panel, (int, str)):
            raise TypeError(f"panel= is a panel's number, from 1, or its id, not {panel!r}")
        self._actions.append((panel, kind, model))
        return self

    def xlim(self, lower: float | str, upper: float | str, *, panel: int | str = 1) -> "ViewBuilder":
        """Show x from `lower` to `upper`: numbers, or ISO dates on a time axis."""
        if not isinstance(lower, str):
            self._x_window = (lower, upper)
        return self._add(panel, "x", ordered(axis_range("x", lower, upper)))

    def ylim(self, lower: float | str, upper: float | str, *, panel: int | str = 1) -> "ViewBuilder":
        """Show y from `lower` to `upper`."""
        return self._add(panel, "y", ordered(axis_range("y", lower, upper)))

    def decorate(self, decoration: Any, *, panel: int | str = 1) -> "ViewBuilder":
        """Draw `decoration` (`vline(...)`, `shade(...)`, or any of pfig's) on the panel."""
        if not isinstance(decoration, (pfig.XSpan, pfig.YSpan, pfig.Rect, pfig.Arrow)):
            raise TypeError(f"a view only sets limits and adds decorations (pfig's XSpan, YSpan, Rect or Arrow), "
                            f"not {type(decoration).__name__}")
        return self._add(panel, "decoration", decoration)

    def vline(self, x: float | str, *, panel: int | str = 1, **style: Any) -> "ViewBuilder":
        return self.decorate(vline(x, **style), panel=panel)

    def hline(self, y: float | str, *, panel: int | str = 1, **style: Any) -> "ViewBuilder":
        return self.decorate(hline(y, **style), panel=panel)

    def vspan(self, lower: float | str, upper: float | str, *, panel: int | str = 1, **style: Any) -> "ViewBuilder":
        return self.decorate(vspan(lower, upper, **style), panel=panel)

    def hspan(self, lower: float | str, upper: float | str, *, panel: int | str = 1, **style: Any) -> "ViewBuilder":
        return self.decorate(hspan(lower, upper, **style), panel=panel)

    def shade(self, *, x: tuple[Any, Any], y: tuple[Any, Any], panel: int | str = 1, **style: Any) -> "ViewBuilder":
        return self.decorate(shade(x=x, y=y, **style), panel=panel)

    def arrow(self, start: tuple[float, float], end: tuple[float, float] | None = None, *, panel: int | str = 1,
              **style: Any) -> "ViewBuilder":
        return self.decorate(arrow(start, end, **style), panel=panel)

    def shade_regions(
        self,
        regions: Sequence[tuple[float, float, str]],
        *,
        colors: Mapping[str, str],
        y: tuple[float, float],
        x: tuple[float, float] | None = None,
        alpha: float = 0.25,
        panel: int | str = 1,
    ) -> "ViewBuilder":
        """Shades each `(start, end, label)` region `colors.get(label)` gives
        a color for, clipped to `x` (or, left unset, whatever `xlim()` last
        set on this view); a region outside that window, or whose label
        isn't in `colors`, is skipped."""

        x_lower, x_upper = x if x is not None else (self._x_window or (None, None))
        for start, end, label in regions:
            color = colors.get(label)
            if color is None:
                continue
            if x_lower is not None and end < x_lower:
                continue
            if x_upper is not None and start > x_upper:
                continue
            clipped_start = max(start, x_lower) if x_lower is not None else start
            clipped_end = min(end, x_upper) if x_upper is not None else end
            self.shade(x=(clipped_start, clipped_end), y=y, color=color, alpha=alpha, panel=panel)
        return self


def unique_views(views: Iterable[ViewBuilder], figure_id: str) -> None:
    """ValueError for a view of another figure, or two of one id."""
    seen: set[str] = set()
    for view in views:
        if view.figure_id != figure_id:
            raise ValueError(f"view {view.id!r} is of figure {view.figure_id!r}, not of {figure_id!r}")
        if view.id in seen:
            raise ValueError(f"figure {figure_id!r} has two views called {view.id!r}")
        seen.add(view.id)


@dataclass(frozen=True)
class FigureParts:
    """A figure ready to be added to a report or written as a package
    (`Figure.to_figure`, `CapturingFigure.to_figure`): pfig's model of the
    figure, its views and the control parameters it uses; the datasets it
    holds (`datasets`, made by its script) and those it refers to
    (`shared`, read from a file, which a report adds); and the files its
    map draws, by their path in a package."""

    figure: pfig.Figure
    views: tuple[pfig.View, ...] = ()
    parameters: tuple[pfig.Parameter, ...] = ()
    datasets: tuple[Dataset, ...] = ()
    shared: tuple[Dataset, ...] = ()
    files: Mapping[str, bytes] = field(default_factory=dict)


def figure_document(parts: FigureParts, parameters: Mapping[str, pfig.Parameter],
                    datasets: Mapping[str, Dataset], *, held: Iterable[str] = ()) -> pfig.FigurePackage:
    """A figure's document (`pfig.FigurePackage`): the figure with its views
    (one named after it when it has none) and the control parameters it uses
    (from `parameters`, by id), listing the datasets it draws (from
    `datasets`, by id) - those in `held` as held, the rest as referenced.
    ValueError, naming the figure, for one the format refuses."""
    figure = parts.figure
    views = list(parts.views) or [pfig.View(id=figure.id)]
    panels = {panel.id for panel in figure.panels}
    for view in views:
        for action in view.actions:
            if action.panel not in panels:
                raise ValueError(f"figure {figure.id!r}: view {view.id!r} names panel {action.panel!r}, which "
                                     "the figure has not")
    used = []
    for parameter_id in used_parameters(figure):
        if parameter_id not in parameters:
            raise ValueError(f"figure {figure.id!r}: it names control parameter {parameter_id!r}, which there "
                                 "is not")
        used.append(parameters[parameter_id])
    held = set(held)
    entries = []
    for dataset_id in used_datasets(figure):
        dataset = datasets.get(dataset_id)
        if dataset is None:
            raise ValueError(f"figure {figure.id!r}: it draws dataset {dataset_id!r}, which there is not")
        entries.append((pfig.HeldDataset if dataset_id in held else pfig.ReferencedDataset).of(dataset.spec))
    document = pfig.FigurePackage(figure=figure, views=views, parameters=used, datasets=entries)
    try:
        pfig.dumps(document)
    except pfig.Error as error:
        raise ValueError(f"figure {figure.id!r}: {error}") from None
    return document


def used_parameters(figure: pfig.Figure) -> list[str]:
    """The ids of the control parameters a figure uses (its artists'
    `visible_when` and its forms' controls), in the order it first names them."""
    used = [artist.visible_when.parameter for panel in figure.panels for artist in panel.artists
            if artist.visible_when is not None]
    used += [control.parameter for form in figure.forms for control in form.controls]
    return list(dict.fromkeys(used))


def used_datasets(figure: pfig.Figure) -> list[str]:
    """The ids of the datasets a figure draws, in the order it first names them."""
    used = [artist.data for panel in figure.panels for artist in panel.artists]
    if figure.table is not None:
        used.append(figure.table.data)
    if figure.map is not None:
        used += [points.data for points in figure.map.points]
    return list(dict.fromkeys(used))


__all__ = [
    "ControlParameter", "ControlParameterDataType", "FigureParts", "ParameterDropdown", "ParameterMatch",
    "ParameterSlider", "TextOption", "ViewBuilder", "arrow", "figure_document", "hline", "hspan", "lowered", "shade",
    "unique_views", "used_datasets", "used_parameters", "vline", "vspan",
]
