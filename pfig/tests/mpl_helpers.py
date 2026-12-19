"""What the pfig.mpl tests share: a captured figure written, opened and drawn back."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from matplotlib.figure import Figure

import pfig
import pfig.mpl
from pfig.mpl.write import write_pfig


def drawn(fig: Any, tmp_path: Path, **draw: Any) -> tuple[Any, pfig.Figure, Any]:
    """`fig` (a configured `CapturingFigure`) built, written as a folder
    package, opened and drawn as any reader draws it, with the datasets it
    refers to: (the matplotlib figure drawn, pfig's model as read, the
    `FigureParts` written). Drawn on a plain matplotlib `Figure()` unless
    `fig=` says otherwise."""
    draw.setdefault("fig", Figure())
    parts = fig.to_figure()
    path = write_pfig(parts, tmp_path / f"{parts.figure.id}.pfigf")
    with pfig.open(path) as opened:
        figure = pfig.mpl.draw(opened, [dataset.spec for dataset in parts.shared], draw.pop("fig"), **draw)
        return figure, opened.package.figure, parts
