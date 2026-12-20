"""figo.mpl: figure packages from matplotlib, and drawn with it.

Needs matplotlib and lightspeed (`pip install "figo-format[mpl]"`); `import figo`
alone loads neither.

Capturing: ordinary matplotlib calls, recorded as a figure package.

    import figo.mpl

    fig, ax = figo.mpl.subplots()
    ax.plot(t, v, label="v")
    ax.set_xlabel("Time (s)")
    fig.configure(id="trace", title="A trace")
    fig.view("start").xlim(0.0, 1.0)
    fig.write_figo("trace.figo")

`with figo.mpl.capture() as figures:` does the same for an unmodified
pyplot script. Arrays become a seriessource recording the package holds,
written with seriessource's writer; a column of a dataset read with
`read_dataset` is referred to rather than copied.

Drawing: a figure package on matplotlib's axes, or as its preview.

    with figo.open("trace.figo") as opened:
        figure = figo.mpl.draw(opened, view="start")
        figure.savefig("trace.png")

Each name is imported when first used, so `import figo.mpl` does not load
pyplot.
"""

from __future__ import annotations

import importlib
from typing import Any

for _needed in ("matplotlib", "lightspeed"):
    try:
        importlib.import_module(_needed)
    except ModuleNotFoundError as _error:  # pragma: no cover - tested in a process without them
        if _error.name != _needed:
            raise
        raise ImportError(f'figo.mpl needs {_needed}, which is not installed; install it with: '
                          'pip install "figo-format[mpl]"') from _error

# Each name, and the module it comes from.
_EXPORTS: dict[str, str] = {
    # Capturing
    "subplots": ".capturing",
    "capture": ".capturing",
    "CapturingFigure": ".capturing",
    "CapturingAxes": ".capturing",
    "CapturingDataset": ".capturing",
    "CaptureWarning": ".capturing",
    # Drawing
    "draw": ".drawing",
    "preview_png": ".drawing",
    "Preview": ".drawing",
    "FigureText": ".text",
    "Source": ".source",
    # Data
    "Dataset": ".data",
    "csv_dataset": ".data",
    "column": ".data",
    "read_dataset": ".data",
    "write_dataset": ".data",
    # What a figure script says beside its calls
    "ControlParameter": ".build",
    "TextOption": ".build",
    "ViewBuilder": ".build",
    "vline": ".build",
    "hline": ".build",
    "vspan": ".build",
    "hspan": ".build",
    "shade": ".build",
    "arrow": ".build",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'figo.mpl' has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS})


__all__ = list(_EXPORTS)
