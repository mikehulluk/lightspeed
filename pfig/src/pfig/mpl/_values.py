"""Python's values as pfig's model holds them, for whatever builds it: the
writer's builders and capture alike.

- `plain`: a numpy scalar as Python's number, which pfig's model holds.
- `axis_range`: the bounds of an axis's limits or decoration: times when they
  are ISO date strings, numbers otherwise; `ordered` puts numbers low to high.
- `panel_axes_id`: the id of a figure's `n`th panel when it names none.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np

import pfig

def plain(value: Any) -> Any:
    """`value`, a numpy scalar (`np.float64(2.5)`) as Python's (`2.5`)."""
    return value.item() if isinstance(value, np.generic) else value


def moment_text(value: str) -> str:
    """A bound on a time axis as the format writes a time: a day
    ("2024-01-01") is its start in UTC ("2024-01-01T00:00:00Z"), where the
    viewer always drew it; anything else is kept as given."""
    try:
        day = date.fromisoformat(value)
    except ValueError:
        return value
    return f"{day.isoformat()}T00:00:00Z" if len(value) == 10 else value


def axis_range(axis: str, lower: float | str, upper: float | str) -> pfig.Range:
    """The range of bounds on one axis: times when they are ISO date
    strings, numbers otherwise."""
    if isinstance(lower, str) or isinstance(upper, str):
        if not (isinstance(lower, str) and isinstance(upper, str)):
            raise TypeError(f"{axis}-axis bounds must both be dates or both be numbers, got {lower!r} and {upper!r}")
        return pfig.TimeRange(start=moment_text(lower), end=moment_text(upper))
    return pfig.NumberRange(lower=plain(lower), upper=plain(upper))


def ordered(range_: pfig.Range) -> pfig.Range:
    """Limits as the viewer always drew them, low to high (an axis drawn
    high to low says `inverted`)."""
    if isinstance(range_, pfig.NumberRange) and range_.lower > range_.upper:
        return pfig.NumberRange(lower=range_.upper, upper=range_.lower)
    return range_


def panel_axes_id(figure_id: str, panel: int = 1) -> str:
    """The id a figure's `panel`th panel is given when it names none.

    Panels are numbered from 1, as they are drawn: the first is
    `<figure>-plot` and the rest `<figure>-plot2`, `-plot3` and so on.
    """
    if panel < 1:
        raise ValueError(f"Panel number {panel!r} must be 1 or more")
    return f"{figure_id}-plot{'' if panel == 1 else panel}"


__all__ = ["axis_range", "moment_text", "ordered", "plain", "panel_axes_id"]
