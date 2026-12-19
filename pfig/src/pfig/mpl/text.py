"""What a figure's text is set in: a FontProperties per kind of figure text.

Handed to every drawing function rather than set through rcParams, which
are process-wide: two figures drawn in different type on one process (two
documents open, or a figure drawn on a worker while another is drawn on the
main thread) would otherwise borrow each other's.

`FigureText.default()` is matplotlib's own type, from its rcParams. Whatever
sets figures in its own type (limelight, from a document's typography)
makes a `FigureText` of its own and passes it in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from matplotlib import rcParams
from matplotlib.font_manager import FontProperties


def _size_pt(size: Any) -> float:
    """An rcParams font size (points, or a name such as "small") in points."""
    return float(FontProperties(size=size).get_size_in_points())


@dataclass(frozen=True)
class FigureText:
    """The type of each kind of figure text: titles, axis labels, tick
    labels, legends, annotations (decorations' labels), the badge a large
    series shows in debug mode, and body text (a figure's notices)."""

    title: FontProperties
    axis_label: FontProperties
    tick_label: FontProperties
    legend: FontProperties
    annotation: FontProperties
    badge: FontProperties
    body: FontProperties
    tick_families: tuple[str, ...]
    tick_size_pt: float
    axis_label_pad_pt: float
    title_pad_pt: float

    @classmethod
    def default(cls) -> "FigureText":
        """matplotlib's own type, as its rcParams say now."""
        families = rcParams["font.family"]
        families = (families,) if isinstance(families, str) else tuple(families)
        tick_size = _size_pt(rcParams["xtick.labelsize"])
        return cls(
            title=FontProperties(size=rcParams["axes.titlesize"], weight=rcParams["axes.titleweight"]),
            axis_label=FontProperties(size=rcParams["axes.labelsize"], weight=rcParams["axes.labelweight"]),
            tick_label=FontProperties(size=tick_size),
            legend=FontProperties(size=rcParams["legend.fontsize"]),
            annotation=FontProperties(),
            badge=FontProperties(size="small"),
            body=FontProperties(),
            tick_families=families,
            tick_size_pt=tick_size,
            axis_label_pad_pt=float(rcParams["axes.labelpad"]),
            title_pad_pt=float(rcParams["axes.titlepad"]),
        )

    def style_ticks(self, axes: Any) -> None:
        """Tick labels are made afresh at every draw, so they are set on the axis, not on each label."""

        axes.tick_params(axis="both", which="both", labelsize=self.tick_size_pt, labelfontfamily=list(self.tick_families))

    def add_legend(self, axes: Any, *args: Any, **kwargs: Any) -> Any:
        return axes.legend(*args, prop=self.legend, title_fontproperties=self.legend, **kwargs)

    def set_title(self, axes: Any, title: str) -> None:
        axes.set_title(title, fontproperties=self.title, pad=self.title_pad_pt)

    def set_xlabel(self, axes: Any, label: str) -> None:
        axes.set_xlabel(label, fontproperties=self.axis_label, labelpad=self.axis_label_pad_pt)

    def set_ylabel(self, axes: Any, label: str) -> None:
        axes.set_ylabel(label, fontproperties=self.axis_label, labelpad=self.axis_label_pad_pt)


__all__ = ["FigureText"]
