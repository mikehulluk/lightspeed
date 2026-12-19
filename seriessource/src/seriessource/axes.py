"""What kind of axis a table's x, or an image's axis, is drawn on
(doc/seriessource.md, sections 13.2 and 18.5): so that a plot puts two
things on one axis only when their kinds are equal."""

from __future__ import annotations

from typing import Any

from .images import ImageAxis
from .ranges import CALENDAR_TYPES, SECONDS
from .recordings import Table


def axis_kind(of: Any) -> str:
    """The kind of axis a table (`ss.Table`, from its x column) or an image
    axis (`ss.ImageAxis`) is drawn on: `utc` (days since 1970, UTC, as
    matplotlib's dates) for datetimes and for calendar periods with a time
    zone, `dates` (days, no time zone) for calendar periods without one,
    `elapsed <unit>` for numbers in a time unit, and `number` for other
    numbers, for a table with no x (row numbers) and for an image axis of
    positions. Two series or images share an axis only if their kinds are
    equal."""
    if isinstance(of, ImageAxis):
        if of.dtype == "datetime":
            return "utc"
        return f"elapsed {of.unit}" if of.unit in SECONDS else "number"
    if not isinstance(of, Table):
        raise TypeError(f"axis_kind takes an ss.Table or an ss.ImageAxis, not {type(of).__name__}")
    column = of.x_column
    if column is None:
        return "number"
    if column.dtype == "datetime":
        return "utc"
    if column.dtype in CALENDAR_TYPES:
        return "utc" if column.time_zone is not None else "dates"
    return f"elapsed {column.unit}" if column.unit in SECONDS else "number"


__all__ = ["axis_kind"]
