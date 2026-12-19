# lightspeed

Fast, zoomable plots of very large series.

A series of tens of millions of samples is too long to draw point by point.
lightspeed reads it once, in chunks, and reduces it into a pyramid of min/max
levels of detail, which it caches in an HDF5 file. A plot then asks for the
x range in view at the resolution the axes can show, and gets back a
min/max envelope of a few thousand buckets whatever the zoom - and the raw
samples once you zoom in far enough. Spikes are never averaged away.

lightspeed plots seriessource `RecordingSpec`s (the `seriessource` package,
in this repository): one column, of one or many parts, in HDF5, NPY, CSV or
whatever else a spec can name. Each part has a pyramid of its own, named by
a key worked out from the spec without opening a file, so a second plot of
the same data is immediate, a checked file that is moved keeps its pyramid,
and several processes can share one cache folder.

## Install

```sh
pip install "lightspeed-series[mpl]"   # with matplotlib plotting
pip install lightspeed-series          # the core only: numpy, h5py and seriessource
```

The PyPI name is `lightspeed-series`; the import name is `lightspeed`.

## With matplotlib

```python
import matplotlib.pyplot as plt
import seriessource as ss
import lightspeed.mpl

spec = ss.from_hdf5("signal.h5", "/y", step="1 ms")   # or from_csv, from_npy, a saved .ssrec, ...

fig, ax = plt.subplots()
plot = lightspeed.mpl.plot_series(ax, spec)   # spec, column=None, **options; re-queries on pan and zoom
plt.show()
```

`plot_series(ax, spec, column=None, **options)` returns a
`lightspeed.mpl.SeriesPlot`: `.view` (its `RecordingView`), `.lines`,
`.fill`, `.badge` (the corner text) and `.message` (what went wrong, or
None). The Axes keeps it alive; it is closed by `plot.close()`, a `with`, or
its figure closing. `column` may be left out when the spec has one column
that is not an x column.

- **x** comes from the table's x column: elapsed time in the start's unit, UTC
  date-times (drawn as matplotlib dates), dates, or plain numbers.
  `ss.axis_kind(table)` says which; an Axes (and the Axes sharing its
  x) draws one kind only.
- **Parts** are drawn as one line, joined where a part runs straight on from
  the one before (`joins_previous`), and broken after a pause, or, with the
  table's `gapOver`, wherever two rows are further apart than it.
- **Status codes** from the spec's `statusCodes`: a code meaning `absent` is
  marked with its label, marker and colour (`missing_styles={code:
  MissingStyle(...)}` overrides them); `skip` is not drawn, and the line
  joins across it.
- **A file that changes** under a plot blanks the series, and its badge says
  what will fix it ("y.npy changed on disk: plot it again", or for a checked
  file "... is not the data this spec was checked against (block 1): restore
  the file, or make the spec again"). A missing file raises at once.
- `progress=lambda done, total: ...` counts the rows being built.
- **Files that grow** are plotted again from `template.scan(since=...)`:
  parts that did not change find their pyramids, and the grown last part's
  is built again whole.
- An Axes-like object with a `__lightspeed_plot_series__` method draws large
  series itself: `plot_series` calls it as `hook(spec, column=column,
  **options)` and returns what it returns.

`examples/seriessource/` shows each of these.

### In pieces

`plot_pieces` draws parts of one or more pyramids as one line, each placed on
the axis by itself. The pieces of one array share its pyramid, so cutting it
up or moving a part along the axis builds nothing.

```python
import dataclasses
from lightspeed import SeriesPiece
from lightspeed.mpl import plot_pieces

piece = SeriesPiece.in_memory(values, dx=0.001)      # its pyramid built now, in memory
plot_pieces(ax, [
    dataclasses.replace(piece, rows=(0, 5_000_000)),
    dataclasses.replace(piece, rows=(9_000_000, 9_200_000), x0=6000.0),
])
```

Samples at uneven x are a pyramid built with x: `SeriesPiece.in_memory(values,
x=times)` places row `k` at `x0 + times[k] * dx`. A recording's pieces, for
some parts or all, are `part_pieces(spec, column, parts=[3, 4])`, which gives
`({part number: SeriesPiece}, close)`; a `PiecewiseView(pieces,
closes=[close])` calls `close` when it is closed. A recording's datetime x is
stored as int64 nanoseconds since 1970 UTC. `missing_styles` is keyed by
status code here as in `plot_series`. Without matplotlib, `PiecewiseView`
gives the frames.

## With anything else

`RecordingView` makes the decisions a plot of a large series needs, so
another plotting tool has only to draw what it is given:

```python
with lightspeed.RecordingView(spec, "force") as view:
    frame = view.frame(x_start, x_end, width_px=800)  # call again on every pan/zoom
    if frame is not None:  # None: the view has not changed since the last frame
        if frame.envelope:
            ...  # a band from frame.y_min to frame.y_max along frame.x
        else:
            ...  # zoomed in to raw samples: one line through frame.y_min
        for kind, (mx, my) in frame.marks.items():
            ...  # zoomed in: a marker at each missing sample
        for kind, rug_x in frame.rug.items():
            ...  # zoomed out: a tick for each bucket holding missing samples
        frame.label  # "min/max · ~4,096 samples/bucket", for a corner badge
```

A frame holds numpy arrays and nothing else: NaN in `y_min`/`y_max` is a gap.
`kind` names the kind of missing sample (a NaN, or a status code meaning
absent), and `view.missing_styles()` gives each a label, marker shape and
colour, so every tool can mark them alike.

`examples/seriessource/09_without_matplotlib.py` asks for frames this way,
with no plotting library at all.

## The parts

| Module | Needs | What it does |
|---|---|---|
| `lightspeed.recording` | numpy, h5py, seriessource | `RecordingView` and `part_pieces`: a spec's column, its pyramids and placing; `pyramid_keys` |
| `lightspeed.axis` | numpy, seriessource | `axis_x`: a part's rows' x, exactly as plots place them |
| `lightspeed.pieces` | numpy, h5py | `SeriesPiece` (`query`, `summarise`) and `PiecewiseView`: parts of series, followed as one; `SeriesPiece.in_memory` |
| `lightspeed.cache`, `lightspeed.pyramid`, `lightspeed.query` | numpy, h5py | Pyramid files (`doc/cache-format.md`, schema 7) and `Pyramid`, read by a piece's query |
| `lightspeed.view` | numpy | `Frame`, `MissingStyle`: what to draw |
| `lightspeed.mpl` | matplotlib (`[mpl]`) | `plot_series`, `SeriesPlot`, `plot_pieces` |

`import lightspeed` does not import matplotlib; the matplotlib names are
only in `lightspeed.mpl` (`import lightspeed.mpl`).

## Cache folder

`cache_folder=...` if given; otherwise `$LIGHTSPEED_CACHE_FOLDER`, then
`lightspeed/` in the user's cache folder, `ss.user_cache_folder()`, where
seriessource keeps its downloads too: `%LOCALAPPDATA%` on Windows,
`~/Library/Caches` on macOS, `$XDG_CACHE_HOME` or `~/.cache` elsewhere. It holds at most 10 GB of pyramids
(`lightspeed.cache_limit(bytes)`, or a size such as `"100 GB"`, changes that for the process); once a view
has built what it needs, those opened least recently are removed.

## Licence

MIT.
