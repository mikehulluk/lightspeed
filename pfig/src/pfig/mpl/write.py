"""Writing a figure as a figure package (`.pfig`, `.pfigf`), with its preview.

`write_pfig` takes a figure ready to write (`FigureParts`: a captured
figure's `to_figure()`, or anything that builds pfig's model): its document
(`build.figure_document`) is checked against its recordings by `pfig.check`,
its preview drawn from the document and recordings (`draw.preview_png`), and
the package written by `pfig.write`.

A zip (`.pfig`) holds copies of every file its datasets read. A folder
(`.pfigf`) names its datasets' files where they are, so the files capture
wrote to the scratch folder (removed when the process ends) are first saved
beside it, in `<name>-data/`.

Writing the same figure twice writes the same bytes: pfig's JSON and zip
are deterministic, and the preview has no matplotlib metadata.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pfig
import seriessource as ss

from .build import FigureParts, figure_document
from .data import Dataset, _in_scratch, save_dataset
from .drawing import Preview, preview_png


def write_pfig(parts: FigureParts, path: str | os.PathLike[str], *, preview: Preview | None = None) -> Path:
    """Write `parts` as the figure package `path`, replacing what is there; return `path`.

    It holds the figure's own datasets (`parts.datasets`) and refers to
    those it draws from a file (`parts.shared`, `read_dataset`), which
    whatever adds the package must have. pfig checks everything against
    the data before anything is written: what it refuses is a `pfig.Error`,
    and a figure that does not hang together (a view of a panel it has not,
    two datasets of one id) a ValueError. `preview` says how its preview is
    drawn (`Preview()` when None).
    """

    target = Path(path)
    kind = pfig.package_kind(target)
    datasets: dict[str, Dataset] = {}
    for dataset in (*parts.shared, *parts.datasets):
        known = datasets.setdefault(dataset.id, dataset)
        if known is not dataset and known.data_sha256 != dataset.data_sha256:
            raise ValueError(f"figure {parts.figure.id!r} draws two different datasets both called {dataset.id!r}")
    parameters = {parameter.id: parameter for parameter in parts.parameters}
    shared = {dataset.id for dataset in parts.shared}
    held = [dataset.id for dataset in parts.datasets if dataset.id not in shared]
    package = figure_document(parts, parameters, datasets, held=held)
    recordings = {item.id: datasets[item.id].spec for item in package.datasets}
    # What a reader would refuse, refused before the preview is drawn.
    pfig.check(package, list(recordings.values()))
    if kind == "folder":
        recordings = _durable(recordings, package, target)
    png = preview_png(package, recordings, preview=preview, files=parts.files)
    return pfig.write(target, package, list(recordings.values()), preview_png=png, map_files=dict(parts.files),
                      overwrite=True)


def _durable(recordings: dict[str, ss.RecordingSpec], package: pfig.FigurePackage,
             target: Path) -> dict[str, ss.RecordingSpec]:
    """A folder package names its held datasets' files where they are: those
    in the scratch folder are saved first in `<name>-data/` beside it
    (replacing what an earlier write saved there), so they outlast this
    process."""
    folder = target.with_name(f"{target.name}-data")
    shutil.rmtree(folder, ignore_errors=True)
    durable = dict(recordings)
    for item in package.datasets:
        spec = recordings[item.id]
        if isinstance(item, pfig.HeldDataset) and any(_in_scratch(file) for file in spec.files()):
            durable[item.id] = save_dataset(spec, folder, item.id, bundle=True)
    return durable


__all__ = ["write_pfig"]
