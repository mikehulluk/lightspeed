# figo examples

The interface, written before the code. The `*.spec.json` files are what a
package's `spec.json` holds ([../doc/figo-format.md](../doc/figo-format.md));
their `dataSha256` values are placeholders, with no recordings behind them.
The Python examples run (`tests/test_examples.py` runs each); 05 and 06 write what they make to `examples/_build/`.

| File | Shows |
|---|---|
| [`01-time-series.spec.json`](01-time-series.spec.json) | a large recording (referenced, shared by a data step) drawn as a `timeSeries` envelope over a held one's stepped `line`, on two time panels that pan together; a second view zoomed to an hour |
| [`02-phase-plot.spec.json`](02-phase-plot.spec.json) | a phase plot: a `line` and a `scatter` of two columns of one table (`x: "prey"`, `y: "predator"`), neither of them the table's x column, coloured by a third; a labelled point |
| [`03-scatter.spec.json`](03-scatter.spec.json) | a scatter of data that is not over time (salinity against depth), coloured and sized by columns, on a log axis with limits |
| [`04-parameters.spec.json`](04-parameters.spec.json) | a dropdown on a discrete parameter and a slider on an integer one, each choosing artists by `visibleWhen`; a view adding a time span |
| [`05-image.spec.json`](05-image.spec.json) | an `image` artist (a camera frame in grey, to scale) on an `inverted` y axis, so row 0 is at the top |
| [`06-table.spec.json`](06-table.spec.json) | a figure that is a table: the first rows of 03's dataset, a column formatted, a bold header |
| [`07-map.spec.json`](07-map.spec.json) | a figure that is a map: a `geoJson` layer of the countries (`maps/countries.geojson`, held in the package) under points coloured by country, with limits |
| [`01_build_in_code.py`](01_build_in_code.py) | the model: 02's document built in code, `dumps` and `loads`; every document above read and written back |
| [`02_write_and_open.py`](02_write_and_open.py) | `write` and `open`: a held and a referenced recording, a zip and a folder, the same bytes twice, `check` with the referenced data |
| [`03_images.py`](03_images.py) | images: a camera frame upright and to scale; a spectrogram on the time axis of its sound; what an image may not be |
| [`04_refusals.py`](04_refusals.py) | refusals, each naming its place: unknown fields and kinds, `null`, enumerations, colours, cross-references, versions, JSON, package entries |
| [`05_capture.py`](05_capture.py) | `figo.mpl` (the `mpl` extra): a matplotlib script whose calls are captured as a figure package, its arrays written with seriessource's writer; a view; an unmodified pyplot script under `capture()` |
| [`06_draw.py`](06_draw.py) | `figo.mpl.draw` and `preview_png`: a package built with the model drawn whole, as one of its views with a parameter set, opened from disk, and on a figure of your own |
