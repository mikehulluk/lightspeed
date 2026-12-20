# figo

Installed with `pip install figo-format`, imported as `figo`.

The `.figo` figure-package format: one figure, compiled, with its views,
its parameters and the seriessource recordings it draws, in a zip (`.figo`)
or a folder (`.figof`). The format is
[doc/figo-format.md](doc/figo-format.md) (version 3); examples, each run by
the tests, are in [examples/](examples/README.md).

figo is the format and nothing else. It draws nothing, and depends on
[seriessource](../seriessource) alone: no matplotlib, Qt, Typst, Pillow,
lightspeed or limelight (a test holds it to that). limelight writes and
reads its figure packages with it; renderers read its model.

The one part that draws is `figo.mpl`, the `mpl` extra (`pip install
"figo-format[mpl]"`, which brings matplotlib and lightspeed): figure packages
captured from ordinary matplotlib calls, and drawn with matplotlib.
`import figo` never loads it.

Its principle is the format's: **it works, or it explodes when it might be
wrong.** Anything it does not know is refused, with the place it is, as a
JSON path: `figure.panels[0].artists[2].colormap: 'jet' is not one of ...`.

## Using it

```python
import numpy as np
import figo
import seriessource as ss

with ss.RecordingWriter("readings.h5") as out:              # a checked recording of two columns
    out.table("t", columns=[ss.Column("temperature", "double", unit="°C"),
                            ss.Column("pressure", "double", unit="kPa")])
    out.write("t", {"temperature": np.linspace(20, 80, 50), "pressure": np.linspace(100, 160, 50)})
readings = out.spec

package = figo.FigurePackage(
    datasets=[figo.HeldDataset.of(readings)],
    figure=figo.Figure(id="scatter", title="Pressure against temperature", panels=[
        figo.Panel(id="plot", x=figo.ContinuousAxis(label="Temperature", unit="°C"),
                   y=figo.ContinuousAxis(label="Pressure", unit="kPa"),
                   artists=[figo.Scatter(data=readings.id, x="temperature", y="pressure", color="#2c7fb8")])]),
    views=[figo.View(id="scatter")])

png = open("preview.png", "rb").read()                       # a PNG the caller drew
figo.write("scatter.figo", package, [readings], preview_png=png)
with figo.open("scatter.figo") as opened:                    # entries, document and held data, all checked
    print(list(opened.held))                                 # ['readings']
```

A package may also draw recordings it does not hold
(`figo.ReferencedDataset.of(spec)`): whoever adds the figure checks them,
`figo.check(opened.package, [*opened.held.values(), *referenced])`.

## API

**The model** (`figo.model`, all exported from `figo`): frozen dataclasses,
one per object of the format, every field by keyword and named as the
format names it in snake_case. An optional field left out is `None` and
is not written; lists are kept as tuples.

| Format | Classes |
|---|---|
| the document | `FigurePackage(figure, views, datasets=(), parameters=())` |
| datasets | `HeldDataset(id, data_sha256)`, `ReferencedDataset(...)`, each with `.of(spec)` |
| the figure | `Figure(id, title, caption, size, panels, table, map, forms)` (exactly one of `panels`, `table`, `map`), `Size(width, aspect)`, `Millimetres(value)`, `Percent(value)` |
| panels | `Panel(id, x, y, artists, decorations, title, caption, legend, height, frame)`, `Frame(left, bottom, width, height)` |
| axes, ranges | `ContinuousAxis(label, share_group, limits, inverted, unit, scale)`, `TimeAxis(... calendar)`, `DiscreteAxis(label, share_group, inverted, categories)`, `NumberRange(lower, upper)`, `TimeRange(start, end)` |
| artists | `Line`, `Scatter`, `Stem`, `TimeSeries`, `Image`, `Fill(color, alpha, baseline)`, `VisibleWhen(parameter, equals)` |
| decorations | `XSpan(range, ...)`, `YSpan`, `Rect(x_range, y_range, ...)`, `Arrow(start, end, ...)` |
| tables, maps | `Table(data, ...)`, `ColumnFormat`, `CellStyle`, `Auto()`, `Share(value)`; `Map(layers, points, ...)`, `GeoJsonLayer(file, ...)`, `MapPoints`, `MapLimits` |
| parameters, forms | `DiscreteParameter(id, label, options, default)`, `Option(value, label)`, `IntegerParameter(id, label, min, max, default)`, `FloatParameter`; `Form(controls, ...)`, `Dropdown(parameter, label)`, `Slider` |
| views | `View(id, actions)`, `SetLimits(panel, axis, range)`, `AddDecoration(panel, decoration)` |

Unions, for annotations: `Dataset`, `Axis`, `Range`, `Artist`, `Decoration`,
`Parameter`, `Control`, `Action`. Constants: `FORMAT_VERSION` (3),
`COLORMAPS`, `CATEGORY_COLORMAPS`, `MARKERS`, `MAX_ARTIST_ROWS`
(1,000,000), `MAX_IMAGE_CELLS` (16,777,216), `ZIP_SUFFIX`, `FOLDER_SUFFIX`.

**Functions**

- `figo.loads(data: bytes | str) -> FigurePackage`: a `spec.json`, every
  rule of the document checked (`FormatError`).
- `figo.dumps(package) -> bytes`: the same rules, then canonical bytes,
  written by `ss.write_json` (keys sorted, two-space indent, UTF-8, a final
  newline, only the fields set, a whole number as an integer): the same
  document is always the same bytes.
- `figo.validate(obj)`: every rule that needs no data, for any object of the
  model (a package, or a `Panel`, a `Line`, ... by itself), so a builder
  can refuse a wrong value where it is made (`FormatError`, its path from
  `obj`).
- `figo.check(package, recordings: list[ss.RecordingSpec])`: the document
  against a recording of each of its datasets, each found by its id
  (`DataError`; two of one id are a `ValueError`). Recordings it does not
  list are ignored.
- `figo.write(path, package, recordings, *, preview_png: bytes,
  map_files=None, overwrite=False) -> Path`: checks everything (`recordings`, a list, holds a
  recording of every dataset the package lists, held and referenced, and no other; `map_files`
  the bytes of each GeoJSON file the map's layers name, by that name), then
  writes a zip (`*.figo`: the held recordings' files copied in by
  `ss.bundle`, verified) or a folder (`*.figof`: they are named where they
  are), deterministically, replacing `path` only once whole.
- `figo.open(path) -> OpenedPackage`: a package read and checked: its
  entries (nothing unlisted), its document, its held recordings (confined;
  each the one listed, every array with block checks) and everything drawn
  from them. `OpenedPackage` has `path`, `package`, `held` (recordings by
  id), `preview_png`, `map_files` (the GeoJSON files' bytes, by name), and
  `close()` (a context manager), which removes a zip's scratch folder.
- `figo.package_kind(path)` (`"zip"` or `"folder"`), `figo.dataset_path(id)`
  (`datasets/<id>.ssrec`).

**Errors**: `figo.Error`, with `path` (the JSON path, or `""`) and `text`;
its kinds `FormatError` (the document), `DataError` (against its data) and
`PackageError` (entries, files, writing). A numpy scalar anywhere in the
model is a `TypeError`: figo holds Python's own numbers.

## figo.mpl: capturing and drawing with matplotlib

```python
import figo.mpl

fig, ax = figo.mpl.subplots()                      # plt.subplots, each call also recorded
ax.plot(t, v, label="v")                           # a figo.Line over a recording the package holds
ax.axvspan(1.0, 2.0, label="stimulus")             # a figo.XSpan
fig.configure(id="trace", title="A trace")
fig.view("trace-start").xlim(0.0, 1.0)
fig.write_figo("trace.figo")                       # checked by figo, its preview drawn from the package

with figo.open("trace.figo") as opened:
    figo.mpl.draw(opened, view="trace-start").savefig("trace.png")
```

- **Capturing**: `subplots(...)` returns matplotlib's own shapes, a
  `CapturingFigure` and `CapturingAxes`; `with capture() as figures:` does
  the same for an unmodified pyplot script. Arrays become a recording
  written with seriessource's writer (a large series through lightspeed); a
  column of a dataset read with `read_dataset` is referred to, not copied.
  What a package cannot hold still draws, with a `CaptureWarning`.
  `CapturingFigure` has `configure(id=, title=, caption=, size=, forms=,
  ...)`, `view(id)` (a `ViewBuilder`: `.xlim`, `.ylim`, `.vline`, `.shade`,
  ...), `to_figure()` and `write_figo(path, *, preview=None)`.
- **Drawing**: `draw(package, recordings=(), fig=None, *, view=None,
  parameters=None, width=680, text=None, files=None)` draws a
  `FigurePackage` (with its recordings) or an `OpenedPackage` on `fig`, or
  on a figure of its own; `preview_png(package, recordings, *,
  preview=Preview())` is the PNG a package holds. `Preview(column_px, dpi,
  text, draft)` says how. `FigureText` is what a figure's text is set in
  (`FigureText.default()`, matplotlib's own); `Source` is what drawing
  reads, for a viewer that draws many figures, and
  `figo.mpl.drawing.render_figure_view(source, fig, *, figure=None,
  view=None, parameter_values=None, ...)` draws one of its views by id
  (its actions applied), or a figure as written by id: give exactly one.
  It looks the view up in `source.views`; a view fixes no parameter
  values, so `parameter_values` (by default the source's current ones)
  are drawn whichever view it is.
- **Data and builders**: `Dataset`, `read_dataset`, `write_dataset`,
  `csv_dataset`, `column`; `ControlParameter` (`.when()` for an artist's
  `visible_when=`, `.dropdown()`, `.slider()`), `TextOption`, and the
  decorations `vline`, `hline`, `vspan`, `hspan`, `shade`, `arrow`.

Examples: [05_capture.py](examples/05_capture.py),
[06_draw.py](examples/06_draw.py).

## Developing

From this folder, in the repository's uv workspace:

    uv run --with pytest --with hypothesis --with h5py pytest -q
