# The `.figo` format, version 3

Status: **accepted and built** (2026-12-19), in the package `figo`
(this folder's parent; [`../README.md`](../README.md) gives its API). It
defines what a figure package holds as a format in its own right, read and
written by `figo` without limelight, matplotlib or any renderer. limelight
writes packages through it; any other program may. Version 2, limelight's
before this one, is described only in "Changes from version 2" (section 14);
nothing reads it. A version 2 package is refused with "rebuild it".

The format and package were named pfig (`.pfig`, `.pfigf`, `"pfig": 3`) until 2026-12-20, when they became figo, as pfig is taken on PyPI; older notes and commits say pfig. On PyPI the package is figo-format (the name figo is reserved there); it is imported as `figo`.

Examples in this form: [`../examples/`](../examples/README.md), five
documents and four Python examples, each run by the tests. Section 15 has
the decisions behind the format; section 16 those made while building it.

Principle: **it works, or it explodes when it might be wrong.** Anything
the reader does not know (a kind, a field, an enumeration value, a package
entry) is refused with an error naming where it is. Nothing is dropped,
guessed or repaired.

## 1. Rules for every JSON object

These follow seriessource's rules (doc/seriessource.md 4.1), so figure
documents and seriessource's read alike.

- **Tagged.** An object that is one of several kinds has `"kind"`. No
  object is recognised by which fields it has. `kind` is never a field of
  anything else.
- **camelCase** field names.
- **Closed.** Every object has exactly the fields this document lists for
  its kind. An unknown field is refused, not ignored, at every level.
- **Optional means absent.** An optional field that is left out takes the
  default given here. `null` is never a value: a field holding `null` is
  refused, as seriessource refuses it. A writer leaves out every field it did not set, and never writes a default
  it filled in.
- **One JSON type per field.** Where a value may be a number or a time,
  the two are different kinds of object (`range`, section 8.4).
- **Numbers** are finite JSON numbers. "Integer" fields hold JSON integers
  within ±(2^53 − 1). There are no NaN or infinities.
- **Times** are ISO 8601 text with `Z` or an offset
  (`"2026-12-18T09:00:00Z"`), to the nanosecond at most.
- **Ids** match `[A-Za-z0-9][A-Za-z0-9._-]*`, seriessource's id rule, and
  are unique among ids of their own sort in the document. Only datasets,
  parameters, the figure, panels, views and share groups have ids.
- **Errors** name the place of what is wrong as a JSON path from the
  document: `figure.panels[0].artists[2].colormap`.
- **Names of columns** are a recording's column names, as seriessource
  defines them.
- **Colours** follow seriessource's colour rule: `#rrggbb` or `#rrggbbaa`
  (hex digits, either case), or one of the 148 CSS colour names in any case.
  matplotlib's other forms (`"C0"`, `"0.5"`, tuples) are refused. Capture
  writes them as hex.
- **Display text** (titles, labels, captions) is Unicode text drawn as
  written. A newline is a line break, and `$` is a dollar sign (decision 3).
- **Lengths**: `lineWidth`, `edgeWidth` and label offsets are in points
  (1/72 inch); a marker `size` is an area in points squared; a figure width
  is in millimetres or a percentage of the text column; `frame` values are
  fractions of the figure.

## 2. The package

A figure package is one figure, compiled, with the data it holds. It comes
as a **zip** (`.figo`, self-contained) or a **folder** (`.figof`, which may
name data files outside it, as a build's working folder holds them). The
two hold the same entries:

| Entry | Required | Holds |
|---|---|---|
| `spec.json` | yes | the document (section 3), UTF-8 |
| `preview.png` | yes | a PNG of the figure as its writer's renderer drew it, to look at without a renderer. Bytes the writer gives: `figo` neither draws nor reads one (it checks only that they start as a PNG). Never read by a renderer and never carried into a project |
| `datasets/<id>.ssrec` | one per held dataset | a seriessource recording (section 4) |
| the files those `.ssrec`s name | as named | paths relative to the `.ssrec`. In a zip, copies under `datasets/<id>/`, made by `ss.bundle` and verified against the recording's checks when written. In a folder, wherever they are (a file outside the folder only for an array with block checks) |
| `maps/<name>.geojson` | one per file the map's layers name (10) | a GeoJSON file (RFC 7946): UTF-8 JSON, no byte order mark, no NaN or Infinity, its top-level object's `type` one of `FeatureCollection`, `Feature`, `Point`, `MultiPoint`, `LineString`, `MultiLineString`, `Polygon`, `MultiPolygon`, `GeometryCollection`. Checked when written and when read; `figo.write` takes their bytes (`map_files={"maps/coast.geojson": b"..."}`) and `figo.open` gives them (`opened.map_files`) |

Any other entry is refused, as is a held dataset with no `.ssrec`, an
`.ssrec` the document does not list, a GeoJSON file the map names that is
not there (or one given to `figo.write` that it does not name), and a member path that is absolute,
holds `\`, `:`, an empty part, `.` or `..`.

- **Reading.** A zip is never read in place: it is extracted whole into a
  scratch folder and its `.ssrec`s loaded with `confine=True` (no path
  leaves the package). A folder's are loaded where they are with
  `confine="checked"` (a path may leave the folder only for an array with
  block checks). A zip's entries are files only: a folder entry, a link
  entry or a name given twice is refused. Every held recording has block
  checks on every array, is the recording the document lists (`id`,
  `dataSha256`), and is checked against the figure (section 13).
- **Writing** is deterministic: `spec.json` is the document as
  seriessource's one JSON writer writes it (`ss.write_json`): keys sorted,
  two-space indent, UTF-8 not escaped, a final newline, and only the fields
  that were set. A number is written in the shortest form that reads back
  exactly, and **a whole number as an integer** (within ±(2^53 − 1)): `2.0`
  is written `2`, so one number is always the same bytes. A reader takes
  either for a number field; zip entries are in name order, each dated
  1980-01-01 00:00:00 with mode 0644 (Unix), HDF5 files (`.h5`, `.hdf5`)
  stored and every other entry deflated. The same figure, with the same
  data and preview, writes the same bytes. (A writer's preview should have
  no `Software` or date metadata, so that it too is the same bytes.)
- A held recording reading `url` files keeps them remote: a zip holds its
  `.ssrec` only. One reading both `url` files and local files is refused
  (a package copies files in and leaves urls remote, one or the other).
- A package is written beside its target and renamed into place once
  complete; a failed write leaves the target as it was.

## 3. The document

```json
{
  "figo": 3,
  "kind": "figurePackage",
  "datasets": [...],
  "parameters": [...],
  "figure": {...},
  "views": [...]
}
```

| Field | Type | Required | Rule |
|---|---|---|---|
| `figo` | integer | yes | the format version, `3`. Any other is refused before anything else is read: "made by another version of figo; rebuild it" |
| `kind` | `"figurePackage"` | yes | |
| `datasets` | list of dataset entries (4) | yes, may be empty | each id once |
| `parameters` | list of parameters (11) | yes, may be empty | exactly those the figure uses: one named by no control and no `visibleWhen` is refused, as is a use of one not listed |
| `figure` | figure (5) | yes | |
| `views` | list of views (12) | yes, at least one | |

## 4. Data: datasets

A figure's data are seriessource recordings (`RecordingSpec`, `.ssrec`).
seriessource defines them, reads them, checks their values block by block,
owns their files (local, bundled or remote `url`) and their signatures.
This format adds no data format of its own and never describes a column's
type, unit or file.

```json
{"kind": "held", "id": "readings", "dataSha256": "b2d5…1c27"}
{"kind": "referenced", "id": "rig", "dataSha256": "9f1e…07aa"}
```

| Field | Type | Rule |
|---|---|---|
| `kind` | `"held"` or `"referenced"` | |
| `id` | id | the recording's own `id` |
| `dataSha256` | 64 lowercase hex | seriessource's identity of the recording's values |

- **held**: the package holds the recording, `datasets/<id>.ssrec`. On
  reading, the `.ssrec`'s `id` must be `id` and its `dataSha256` must be
  `dataSha256`, or the package is refused.
- **referenced**: the figure draws a recording a build step shared
  (`read_dataset`) and the package does not hold. Whoever adds the figure
  (a report) must have a recording of that id with that `dataSha256`, or
  adding it is refused ("one of the two is stale"). The columns needed are
  those the figure names (section 13), not listed here.
- **Remote data** is a held recording whose arrays are `url` files
  (seriessource 5.5): the package holds the `.ssrec`, with each file's
  `sha256` and block checks, not the file. Downloading is seriessource's
  (`ss.downloads.fetch`); a file not downloaded leaves the figure undrawn with a
  Download action, never drawn from unchecked bytes.
- **Signatures** are the recording's own (`signatures` in the `.ssrec`,
  each with `signedDigest`, the hex of the recording's signing digest,
  seriessource 7.5) and are checked by whoever reads them (limelight's `LL
  verify`). The figure document is not signed (decision 4).

## 5. The figure

```json
{"id": "populations", "title": "Populations over time", "caption": "…",
 "size": {"width": {"kind": "percent", "value": 80}, "aspect": 0.5},
 "panels": [...], "forms": []}
```

| Field | Type | Default | Rule |
|---|---|---|---|
| `id` | id | required | |
| `title` | text | required | non-empty |
| `caption` | text | none | |
| `size` | `{"width"?, "aspect"?}` | the column's width; aspect from the stacked panels | `width` is `{"kind": "mm", "value": > 0}` or `{"kind": "percent", "value": 0 < v ≤ 100}`; `aspect` (height / width) > 0 |
| `panels` | list of panels (6) | none | one or more |
| `table` | a table (9) | none | |
| `map` | a map (10) | none | |
| `forms` | list of forms (11) | required, may be empty | |

A figure is exactly one thing: `panels` (one or more), one `table`, or one
`map`. A figure with none of them, or with two (panels and a table, a
table and a map...), is refused: a report shows a table or a map as a
figure of its own.

## 6. Panels

A panel is one set of axes.

```json
{"id": "plot", "title": "Prey", "height": 2, "legend": true,
 "x": {"kind": "time"}, "y": {"kind": "continuous", "label": "Count"},
 "artists": [...], "decorations": [...]}
```

| Field | Type | Default | Rule |
|---|---|---|---|
| `id` | id | required | unique among the figure's panels; what a view's action names |
| `title`, `caption` | text | none | |
| `x`, `y` | axis (7) | required | |
| `artists` | list of artists (8) | required, may be empty | drawn in list order, the first lowest |
| `decorations` | list of decorations (8.5) | `[]` | drawn after the artists, in list order |
| `legend` | boolean | `true` | true: a legend when any artist has a `label`; false: none |
| `height` | number > 0 | 1 | a stacked panel's height relative to the others'; refused with `frame` |
| `frame` | `{"left", "bottom", "width", "height"}` | stacked | the panel's exact place, fractions of the figure, as matplotlib's `add_axes`; within 0..1, width and height > 0. A framed panel leaves the stack and its margins are the author's |

Panels without a `frame` are stacked top to bottom in list order, their
margins fitted to their labels.

## 7. Axes

```json
{"kind": "continuous", "label": "Pressure", "unit": "kPa", "scale": "log", "limits": {"kind": "number", "lower": 1, "upper": 1000}}
{"kind": "time", "label": "Date", "calendar": "day", "shareGroup": "dates"}
{"kind": "discrete", "label": "Region", "categories": ["North", "South"]}
```

Every axis has:

| Field | Type | Default | Rule |
|---|---|---|---|
| `kind` | `"continuous"`, `"time"`, `"discrete"` | required | |
| `label` | text | none | |
| `shareGroup` | id | see below | axes naming one group pan and zoom together; every axis of a group has the same kind, the same kind-specific fields (`unit`, `scale`, `calendar`, `categories`) and the same `inverted`; `label` and `limits` may differ. A default left out equals the default said |
| `inverted` | boolean | `false` | drawn from high to low (`imshow` puts row 0 at the top this way) |
| `limits` | range (8.4) | from the data | the range's kind matches the axis: `number` on continuous, `time` on time; refused on discrete |

An x axis with no `shareGroup` is linked to every other such x axis of the
figure, so a stack of panels reads as one: those axes are one group, and
are refused unless they are alike as a group's are. A y axis with none is
linked to nothing. Groups are the figure's own: a project keeps each
figure's groups apart.

| Kind | Its own fields |
|---|---|
| `continuous` | `unit` (text, default none, shown with the label), `scale` (`"linear"` default, `"log"`: every limit, its own and a view's, > 0; a drawn value ≤ 0 is missing) |
| `time` | `calendar`: `"instant"` (default: moments, drawn in UTC), `"day"` (whole days), `"month"` (calendar months) |
| `discrete` | `categories`: non-empty list of distinct text; fixes the order, and a value drawn on the axis that is not one is an error when drawn. Absent: categories in order of first appearance across the panel's artists |

What each kind places: a continuous axis places numbers; a time axis
places moments (a recording's `datetime` x or columns, or a calendar x
with a time zone) and days (a calendar x without one); a discrete axis
places any column's values as text. Elapsed time (a number in a time unit)
is a number: it goes on a continuous axis, whose label says the unit.

## 8. Artists, and how they name their data

### 8.1 Naming data

Every artist names **one dataset** by id, `data`, and **columns of it** by
name: `y`, and as its kind allows `x`, `colorBy`, `sizeBy`. Column names
are unique within a recording, so a column names its table; every column
one artist names must be in **one table** of that dataset, or the package
is refused. An `image` artist names an **image** of the dataset instead
(`image`, section 8.3): a recording's `images` sit beside its `tables`
(doc/seriessource.md, sections 5.6 and 7.8), and a name is a column or an image,
never both. There is no panel-wide default dataset or x: each artist says
its own.

**Any column may be x.** An artist's `x` may be any column of the table:
its x column, or any other (a phase plot of predator against prey, a
scatter of pressure against temperature, rows in any order). Left out, x
is the table's **x column** (seriessource 7.2), and in a table with no x
column, the row number from 0. `timeSeries` always draws against the
table's x column.

### 8.2 The kinds

| Kind | Draws | Rows |
|---|---|---|
| `line` | a line through `(x, y)` in row order; markers alone with `lineStyle: "none"` | at most 1,000,000 (the table's), else refused: "draw it with a timeSeries artist" |
| `scatter` | a marker at each `(x, y)`, optionally coloured and sized by columns | at most 1,000,000 |
| `stem` | a vertical line from `baseline` to each `(x, y)`, with a marker | at most 1,000,000 |
| `timeSeries` | a min/max envelope of `y` over the table's x column, at one bucket per pixel, raw samples when zoomed in (drawn by lightspeed) | any number |
| `image` | an image of the recording, each cell coloured by its value: its columns across x, its rows up y | at most 16,777,216 cells (4,096²), else refused: "crop or downsample it before writing it" |

A line breaks where a part of the table does not join the one before
(seriessource 7.3). A null or NaN cell is a missing sample.

Fields every artist has:

| Field | Type | Default | Rule |
|---|---|---|---|
| `kind` | as above | required | |
| `data` | dataset id | required | listed in `datasets` |
| `y` | column | required, except on `image` | |
| `label` | text | none | its legend entry; unlabelled artists have none |
| `visibleWhen` | condition (11.3) | always shown | |

### 8.3 Fields of each kind

**line**

| Field | Type | Default | Rule |
|---|---|---|---|
| `x` | column | the table's x column | |
| `color` | colour | the renderer's cycle | |
| `alpha` | 0..1 | 1 | |
| `lineStyle` | `"-"`, `"--"`, `"-."`, `":"`, `"none"` | `"-"` | `"none"` needs a `marker` |
| `lineWidth` | number > 0, points | 1.5 | |
| `drawStyle` | `"straight"`, `"stepsPre"`, `"stepsPost"`, `"stepsMid"` | `"straight"` | how samples join; steps hold a value back to the previous sample, forward to the next, or to halfway |
| `marker` | marker code | none | one of `. , o v ^ < > 1 2 3 4 8 s p P * h H + x X D d \| _` |
| `missingMarker` | `"cross"`, `"none"` | `"cross"` | `cross`: a small red cross at a missing sample's x, at the last good value; `none`: a gap |
| `fill` | `{"color", "alpha"?, "baseline"?}` | no fill | shades between the line and `baseline` (number, default 0); `alpha` 0..1, default 1; follows `drawStyle` |

**scatter**

| Field | Type | Default | Rule |
|---|---|---|---|
| `x` | column | the table's x column | |
| `color` | colour | the renderer's cycle | refused with `colorBy` |
| `colorBy` | column | none | numbers: a continuous colour scale; text or categories: one colour per category |
| `colorbar` | boolean | `true` | only with a numeric `colorBy` |
| `colorLabel` | text | the `colorBy` column's name | only with `colorbar` true |
| `sizeBy` | column | none | numbers, each point's area |
| `size` | number > 0, points² | 24 | refused with `sizeBy` |
| `marker` | marker code | `"o"` | |
| `alpha` | 0..1 | 1 | |
| `edgeColor` | colour | `white` | |
| `edgeWidth` | number ≥ 0, points | 0.45 | |

**stem**

| Field | Type | Default | Rule |
|---|---|---|---|
| `x` | column | the table's x column | |
| `baseline` | number | 0 | |
| `color` | colour | the renderer's cycle | |

**timeSeries**

| Field | Type | Default | Rule |
|---|---|---|---|
| `color` | colour | the renderer's cycle | the envelope's edges, and the line zoomed in |
| `fillColor` | colour | `color` | the band between the edges |
| `fillAlpha` | 0..1 | 1 | |
| `targetBuckets` | integer ≥ 1 | one per pixel column | caps the buckets drawn |
| `missingMarker` | `"cross"`, `"none"` | `"cross"` | applies zoomed in to raw samples |

**image**

```json
{"kind": "image", "data": "camera", "image": "frame",
 "colormap": "gray", "vmin": 0, "vmax": 4095, "colorbar": true, "colorLabel": "Counts",
 "aspect": "equal", "interpolation": "nearest"}
```

| Field | Type | Default | Rule |
|---|---|---|---|
| `image` | image name | required | one of the recording's `images` (not a column) |
| `colormap` | name | `"viridis"` | one of a fixed list every renderer draws the same: `viridis`, `plasma`, `inferno`, `magma`, `cividis`, `gray`, `Greys`, `RdBu`, `coolwarm`, `PuOr`, `BrBG`, `twilight`, each also with `_r`; and for a `category` image, `tab10` (at most 10 categories) or `tab20` (at most 20), one colour a category in their order. A category image names one of the two; any other image may not |
| `vmin`, `vmax` | numbers | the finite minimum and maximum of the image | `vmin < vmax`; neither on a category image |
| `scale` | `"linear"`, `"log"` | `"linear"` | `log` needs `vmin`, > 0; not on a category image |
| `colorbar` | boolean | `true` | |
| `colorLabel` | text | the image's label and unit | refused with `colorbar` false |
| `interpolation` | `"nearest"`, `"auto"` | `"nearest"` | `auto`: antialiased when there are more cells than pixels |
| `aspect` | `"auto"`, `"equal"` | `"auto"` | `equal` needs both image axes numbers (`double`) in one unit, or both positions |
| `alpha` | 0..1 | 1 | |
| `missingColor` | colour | transparent | NaN cells, and values ≤ 0 on a log scale |

There is no `transpose`: an image's columns (its second index, its
`columnAxis`) always run along the panel's x and its rows (its first index,
its `rowAxis`) up y, placed by the image's coordinates (positions 0..n−1
when it has none). An image file stores row 0 at the top: it is shown
upright by `inverted` on the y axis, or by a row axis whose range steps
down. Each panel axis is the kind its image axis is (`ss.axis_kind`): a
`datetime` image axis (`utc`) on a `time` panel axis, so a spectrogram
shares a time axis with its recording's tables; any `double` axis, elapsed
time included, on a `continuous` one. A discrete axis takes no image.

**Which axes an artist may use**: `line` and `scatter` may use a discrete
x or y; `stem` a discrete x only; `timeSeries` and `image` neither. A
column placed on a continuous axis is a number (`integer`, `natural`,
`double` or `boolean`), on a time axis a moment or a day (`datetime`,
`date`, `calendarPeriod`); text and categories go only on a discrete axis,
which places any column's values as text. A `sizeBy` is an `integer`,
`natural` or `double` column; a `colorBy` a number (a continuous scale) or
`text`, `category` or `boolean` (one colour a category, and no colour bar:
`colorbar` true or a `colorLabel` with them is refused). An artist without
`x`, and every `timeSeries`, is drawn against its table's x column (row
numbers without one), whose kind is `ss.axis_kind(table)`: `utc` and
`dates` on a time axis, `elapsed <unit>` and `number` on a continuous one.
So on a time x axis it needs moments or days, not elapsed time or row
numbers, and on a continuous x axis it may not be moments.

### 8.4 Ranges

```json
{"kind": "number", "lower": 0, "upper": 36.05}
{"kind": "time", "start": "2024-01-01T00:00:00Z", "end": "2024-07-01T00:00:00Z"}
```

`lower ≤ upper`, `start ≤ end`. A range's kind must match the axis it is
on (`number`: continuous; `time`: time). Discrete axes take no ranges.

### 8.5 Decorations

Marks in data coordinates that do not change the axes' limits.

| Kind | Fields | Rule |
|---|---|---|
| `xSpan` | `range` (on x), `label`?, `color`?, `alpha`?, `lineWidth`? | a vertical band; a single dotted line when the bounds are equal. `label` is written beside it, inside the axes |
| `ySpan` | `range` (on y), and the same | the same, horizontal |
| `rect` | `xRange`, `yRange`, `label`?, `color`? (default `#f3d36b`), `alpha`? (default 0.35) | a shaded box; neither range may have equal bounds |
| `arrow` | `start`, `end` (each `[x, y]`, numbers), `label`?, `color`?, `labelAt`? (`"start"` default, `"middle"`), `labelOffset`? (`[dx, dy]` points, default `[8, 8]`) | an arrow; `start` equal to `end` is a labelled point. Only on a panel whose x and y are both continuous |

Span and arrow `color` defaults to `#1f5f73`; `alpha` is 0..1; a span's
`lineWidth` is > 0 and defaults to 1.5, as a line's.

## 9. Tables

A table shows a dataset's columns as rows of text.

| Field | Type | Default | Rule |
|---|---|---|---|
| `title`, `caption` | text | none | |
| `data` | dataset id | required | |
| `table` | table name | the recording's only table | required when the recording has more than one |
| `columns` | list of columns | every column, in order | distinct, all of `table` |
| `rowLimit` | integer ≥ 1 | 2000 | rows beyond it are left out, with a note saying how many |
| `columnFormats` | list of `{"column", "alignment"?, "format"?, "width"?}` | none | `column` is shown; `alignment` `"left"`, `"center"`, `"right"` (default: right for numbers, else left); `format` a Python format spec (`".2f"`), checked; `width` `{"kind": "auto"}` (default), `{"kind": "mm", "value": > 0}` or `{"kind": "share", "value": > 0}` |
| `headerStyle` | list of `"bold"`, `"italic"` | `[]` | |
| `cellStyles` | list of `{"row"?, "column"?, "styles"}` | `[]` | `row`, `column` integers ≥ 0 into the shown grid (absent: every); `styles` non-empty list of `"bold"`, `"italic"` |

## 10. Maps

A map draws GeoJSON layers, and points of datasets over them, over a
longitude/latitude extent.

| Field | Type | Default | Rule |
|---|---|---|---|
| `title`, `caption` | text | none | |
| `limits` | `{"longitudeLower", "longitudeUpper", "latitudeLower", "latitudeUpper"}` | from the points and layers | lower ≤ upper |
| `layers` | list of layers | none | drawn in order, under the points |
| `points` | list of `{"data", "longitude", "latitude", "label"?, "colorBy"?, "sizeBy"?}` | none | columns of one table, as artists' (8.1); longitude, latitude and sizeBy numbers |

A map has at least one layer or one set of points. A layer is of one kind:

| Kind | Fields | Rule |
|---|---|---|
| `geoJson` | `file`, `label`?, `fill`? (default `#eeeeee`), `stroke`? (default `#888888`), `alpha`? (default 0.75) | `file` is `maps/<name>.geojson`, the name a letter or digit, then letters, digits, `.`, `_` or `-`: a GeoJSON file the package holds (section 2). `fill` and `stroke` are colours, `alpha` 0..1 (of the fill). `label` names the layer in a legend |

```json
{"layers": [{"kind": "geoJson", "file": "maps/countries.geojson", "label": "Countries",
             "fill": "#eeeeee", "stroke": "#8a8a8a", "alpha": 0.85}],
 "points": [{"data": "wiki-places", "longitude": "longitude", "latitude": "latitude", "colorBy": "country"}],
 "limits": {"longitudeLower": -6, "longitudeUpper": 2, "latitudeLower": 49, "latitudeUpper": 57.5}}
```

## 11. Parameters, forms and `visibleWhen`

### 11.1 Parameters

A parameter is a named value a reader changes with a control.

```json
{"kind": "discrete", "id": "region", "label": "Region",
 "options": [{"value": "north", "label": "North"}, {"value": "south", "label": "South"}], "default": "north"}
{"kind": "integer", "id": "season", "label": "Season", "min": 1, "max": 8, "default": 1}
```

| Kind | Fields | Rule |
|---|---|---|
| `discrete` | `id`, `label`, `options` (list of `{"value", "label"}`), `default` | at least one option; values distinct; `default` one of them |
| `integer` | `id`, `label`, `min`, `max`, `default` (integers) | `min ≤ default ≤ max` |
| `float` | `id`, `label`, `min`, `max`, `default` (numbers) | `min ≤ default ≤ max` |

Every field is required. A project that adds two figures with a parameter
of one id needs the two to be equal, or adding is refused.

### 11.2 Forms

```json
{"title": "Controls", "caption": "…", "controls": [{"kind": "dropdown", "parameter": "region", "label": "Region"}]}
```

| Field | Type | Default | Rule |
|---|---|---|---|
| `title`, `caption` | text | none | |
| `controls` | list of controls | required, at least one | |

A control is `{"kind": "dropdown" | "slider", "parameter": id, "label"?: text}`
(label default: the parameter's). A `dropdown` sets a `discrete`
parameter; a `slider` an `integer` or `float` one. Any other pairing is
refused.

### 11.3 `visibleWhen`

```json
{"parameter": "region", "equals": "north"}
{"parameter": "season", "equals": 3}
```

An artist with `visibleWhen` is drawn only while the parameter has that
value. `parameter` is a `discrete` parameter (`equals` one of its option
values) or an `integer` one (`equals` an integer within its range; decision
7). A `float` parameter is refused: equality of floats is not a condition.
On paper, and in the preview, a parameter has its `default`.

## 12. Views

A view is the figure as a story places it (`@figure(view-id)`), with
actions applied over the figure for that place.

```json
{"id": "seasons-4-8", "actions": [
  {"kind": "setLimits", "panel": "plot", "axis": "x", "range": {"kind": "number", "lower": 36.05, "upper": 89.95}},
  {"kind": "addDecoration", "panel": "plot", "decoration": {"kind": "xSpan", "range": {"kind": "number", "lower": 36.05, "upper": 46.8}, "label": "Season 4"}}]}
```

| Field | Type | Rule |
|---|---|---|
| `id` | id | unique among the package's views |
| `actions` | list of actions | may be empty: the figure as it is |

| Action | Fields | Rule |
|---|---|---|
| `setLimits` | `panel`, `axis` (`"x"`, `"y"`), `range` | `panel` is a panel's id; the range matches that axis (8.4) |
| `addDecoration` | `panel`, `decoration` | as the panel's own decorations (8.5) |

A view is always of this package's figure: it has no figure reference. A
package has at least one; a writer given none by its user writes one, with
the figure's id and no actions.

## 13. Checking against the data

When a package is read with its datasets (held ones from the package,
referenced ones from whoever adds it), every rule above that names data is
checked, and the package refused if any fails (`figo.check`; `figo.open`
checks what is drawn from the held ones, `figo.write` everything):

- each dataset's recording is the one listed: its `id`, and its
  `dataSha256` (else "one of the two is stale");
- every column a column of its dataset (not an image), every image an
  image (not a column); the columns of one artist or map point list in one
  table; a table's `table` one of the recording's (required when it has
  more than one), its `columns` and `columnFormats` columns of it;
- row and cell limits (8.2), with each table's rows from its parts'
  `rowCount` (a checked recording);
- what each axis may place (7, 8.3), from column types and `ss.axis_kind`;
- an image's axis kinds, colormap, `vmin`, `vmax`, `scale` and `aspect`
  (8.3);
- each held recording's checks, by seriessource (`spec.verify()` in `LL
  verify`; on every read of a block otherwise).

Values are read lazily, when drawn. A value that does not fit when read
(a category not in an axis's `categories`) is an error shown in the
figure's place, naming the dataset.

## 14. Changes from version 2

Version 2's `spec.json` is `package_io.encode` of the writer's Python
dataclasses: each object `{"type": <Python class name>, "fields": {<Python
attribute names>}}`, tuples `{"tuple": [...]}`, dicts `{"dict": [[k, v], ...]}`,
every unset field written as `null`, and several values Dhall source text.
A real one (example 40's `scatter.figo`, abridged):

```json
{"figure": {"type": "FigureSpec", "fields": {"id": "scatter", "map_specs": [], "panels": [
  {"type": "Panel", "fields": {"data": "readings", "x": null, "frame": null, "lines": [], "stems": [], "time_series": [],
   "scatters": [{"type": "ScatterArtist", "fields": {"array": "pressure", "x": "temperature", "data": "readings",
      "color": "#2c7fb8", "alpha": 0.5, "size": 6.0, "color_by": null, "...": null}}],
   "x_axis": {"type": "AxisDataType", "fields": {"kind": "continuous", "scale": "Linear", "share_group": "scatter-share-1", "...": null}}}}]}},
 "views": [{"type": "FigureView", "fields": {"id": "scatter-all", "ref": "scatter", "actions": []}}],
 "controlParameters": []}
```

and a view action is `{"type": "AxesAction", "fields": {"expression":
"Limelight.AxesAction.AxesActionSetLimits\n  (Limelight.AxisLimit.AxisLimitXFloat\n    { xLower = 0.0 …"}}`.

| Version 2 | Version 3 |
|---|---|
| `manifest.json` (`format`, `formatVersion: 2`, `figureId`, `datasets`, `datasetReferences` with `columns`, `preview`) beside `spec.json` | one document, `spec.json`, headed `"figo": 3, "kind": "figurePackage"`; `figureId` is `figure.id`; the preview's name is fixed |
| objects tagged with Python class names, fields with Python attribute names (`color_by`) | `kind` tags where there are kinds, camelCase names, defined here |
| `{"tuple": …}`, `{"dict": …}` wrappers | plain JSON lists and objects |
| unset fields written as `null` | left out; `null` refused |
| Dhall source text in `AxesAction.expression`, `ControlParameterDataType.expression`, `MapAction.expression`, checked for imports | no Dhall anywhere: decorations, limits, view actions and parameters are JSON |
| `datasets` (held) and `datasetReferences` (with `columns`) as two lists | one `datasets` list, `kind` `held` or `referenced`; columns are found from the figure |
| `Panel.lines`, `.scatters`, `.stems`, `.time_series`: one list per kind, drawn in that fixed order | one ordered `artists` list, drawn in its order |
| `Panel.data`, `Panel.x` defaults for the panel's artists (`x` seen as `""`) | each artist's own `data`; `x` absent means the table's x column |
| `array` (the y column) | `y` |
| a line's `x`, rendered as `xOverride`; scatter and stem `x` required | `x` optional on line, scatter and stem, meaning the same everywhere |
| `fill_color`, `fill_alpha`, `fill_baseline` on a line | one `fill` object |
| `linestyle`, `linewidth`, `draw_style` | `lineStyle`, `lineWidth`, `drawStyle` |
| `TimeSeriesArtist.data` required but other artists' optional; `transform: "identity"` | `data` required on all; `transform` gone |
| `StemArtist.baseline` required (a marker for dhall-to-json) | optional, default 0 |
| artist, axis, table, map, form and control `id`s (only error messages read them) | gone; only the figure, panels, views and parameters have ids. Errors name a place by path (`panels[0].artists[2]`) |
| `AxisDataType` with `kind`, `scale: "Linear"`, `calendar: null \| "CalendarDay" \| "monthOrdinal1970"`, `unit` also on discrete axes | `kind` `continuous` / `time` / `discrete`; `scale` `"linear"`/`"log"`; `calendar` `"instant"`/`"day"`/`"month"`; `unit` on continuous only |
| `x_axis`/`y_axis` optional (defaults: continuous, y labelled "Value") | `x`, `y` required |
| axis limits as `set_xlim` actions in `Panel.actions` | `limits` on the axis |
| `AxisLimit` (`AxisLimitXFloat` `xLower`…, `AxisLimitXUtcTime` `xStart`…) | `range`, `number` or `time`; the axis is said by whoever holds it |
| decorators `AxesDecoratorVSpan` / `HSpan` / `Rect` / `Annotation`, `floatingLabel`, `labelOffsetDx`/`Dy` | `xSpan`, `ySpan`, `rect`, `arrow`; `label`; `labelOffset: [dx, dy]` |
| an annotation's label put at the arrow's middle when its text contains "lag" | `labelAt`, said |
| `FigureView.ref` (always the package's figure) and `FigureViewAction {ref, action}` | `ref` gone; each action names its `panel` |
| `controlParameters`; a parameter's `default`, `min`, `max` optional; `time` parameters (which no control can set and nothing reads) | `parameters`; every field required; `time` gone |
| `TextControlParameterMatch {control_parameter, value}`, discrete only | `{"parameter", "equals"}`, discrete or integer |
| `DropdownCtrlSpec` / `SliderCtrlSpec`, identical once rendered (the app picks the widget from the parameter) | `dropdown` / `slider`, each checked against the parameter's kind |
| `frame` on forms, tables and maps (never read) | gone; panels keep it |
| `table_views` (`TableViewSpec`), `map_specs` (`MapSpec`), `forms` (`FormSpec`) | `table`, `map` (one, as the whole figure), `forms` |
| table `Alignment` `"Left"`…, `FontStyle` `"Bold"`, `ColumnWidth` `"auto"` / `{"widthMm"}` / `{"widthShare"}` | `"left"`, `"bold"`, `{"kind": "auto" \| "mm" \| "share"}` |
| `ImageWidth {millimetres_value, percent_value}` | `{"kind": "mm" \| "percent", "value"}` |
| any colour matplotlib accepts (`is_color_like`), e.g. `"C0"` | seriessource's rule: hex or CSS name |
| `DocumentSignature` allowed in the spec (never used) | not in the spec |
| entries the manifest does not name are extracted and ignored | any other entry refused |
| version 1 refused | versions 1 and 2 refused |

## 15. Decisions behind the format

Accepted by the owner (2026-12-19): each the recommendation of limelight's
design (limelight `doc/design/figures-core.md`, "Decisions for the owner"),
numbered as there.

1. **One document per package**: `spec.json` holds the version, the
   datasets, the figure, its views and parameters; there is no
   `manifest.json`.
2. **`null` refused.** An optional field is absent or it is a value, as in
   seriessource. `spec.json` is read by seriessource's own strict reader,
   `ss.read_json`, which refuses `null`, a key given twice, NaN and
   Infinity, a byte order mark and text that is not UTF-8.
3. **`$` in display text** is a dollar sign: renderers escape it so
   matplotlib does not read mathtext. No maths syntax until asked for.
4. **No signature over the figure document.** Data are signed in their
   `.ssrec`s.
5. **Ids scoped to the figure.** Panel ids and share groups are unique
   within a figure; a project keeps figures apart.
6. **Fewer ids.** Only datasets, parameters, the figure, panels, views
   (and share groups, which are names) have ids; artists, axes, tables,
   maps, forms and controls have none. Errors give the JSON path.
7. **`visibleWhen` on integer parameters**, so a slider steps through
   artists (example 04).
8. **Arrows only between continuous axes.**
9. **Maps stay, with GeoJSON layers** (2026-12-19; at first without, as
   a package could not carry their files): a layer names a
   `maps/<name>.geojson` the package holds.
10. **No transposed image**: columns across, rows up (8.3).
11. **`ss.axis_kind`** (seriessource) tells what a table's x or an image
    axis is drawn on: the format needs no lightspeed.
12. (limelight's project names figure documents: limelight's.)
13. **Its own package**: `figo`, in the lightspeed repository beside
    seriessource, which it depends on alone. This replaces figures-core's
    "not a separate repo".
14. **seriessource's colour rule** (`ss.is_color`): `#rrggbb`, `#rrggbbaa`
    or a CSS name.
15. **`line` and `timeSeries` stay two kinds**: one reads a column whole
    (at most 1,000,000 rows), one draws a pyramid's envelope.

**The `image` artist is accepted** with them, as 8.3 gives it, and with
it `inverted` on every axis. Its colormap list and its cap of 16,777,216
cells are rules of the format, refused by `figo`, so every reader and
renderer agrees on them. It follows seriessource's `Array2D` and a
recording's `images` (doc/seriessource.md, sections 5.6 and 7.8).

## 16. Decisions while building (2026-12-19)

Made while `figo` was built, each on the side of refusing what might be
wrong. Each is a test.

1. **The header is `"figo": 3`**, named after the package (it was
   `limelightFigure` in the draft); a version other than 3, or a header that
   is not the integer 3, is refused before anything else is read.
2. **x axes without a `shareGroup` are one group**: they are linked
   (section 7), so they must be alike as a group's are. A figure stacking a
   time panel with a continuous one gives one of them a group of its own.
3. **`inverted` is part of a group's likeness**: axes panned together run
   one way. A default left out equals the default said (`scale` absent is
   `"linear"`).
4. **What an axis places is by type** (7, 8.3): a continuous axis numbers
   and booleans, a time axis `datetime`, `date` and `calendarPeriod`
   columns. limelight's version 2 let either place any of them. A `sizeBy`
   is a number column (not boolean or a date); a `colorBy` a number, or
   text, a category or a boolean, coloured one colour a category; a date
   or time `colorBy` is refused.
5. **`colorbar` is said only with a `colorBy`**, and `colorLabel` is refused
   with `colorbar` false, on a scatter and an image.
6. **A log image says its `vmin`**: the image's own minimum may be ≤ 0.
7. **A category image names `tab10` or `tab20`**: there is no default for
   it. Its colour bar may be shown.
8. **Lists that would be ambiguous are refused**: a column formatted twice,
   a header or cell style twice, a table's column twice, a map with no
   layer and no points, a form with no controls. A `format` is checked by formatting
   `0.0` with it, as limelight did.
9. **JSON**: a key given twice, a byte order mark, text that is not UTF-8,
   `NaN` and `Infinity`, a number too large for a float, and an integer
   beyond ±(2^53 − 1) are refused. Numbers are written as they were given
   (`2` stays `2`, `2.0` stays `2.0`).
10. **Package layout**: a zip's copies of a recording's files are under
    `datasets/<id>/`, so two recordings' files never meet. A folder copies
    nothing, and is refused as the target of a write when a held recording
    reads a file inside the folder it would replace.
11. **Package entries**: a zip holds files only (no folder or link entries,
    no name twice); a folder may hold empty folders, but any file or link
    it does not list is refused, hidden files included.
12. **`figo.write` takes a recording for every dataset** the package lists,
    held and referenced, and refuses one it does not list: a package is
    never written unchecked. `figo.check` ignores recordings it does not
    list (a report holds many). `figo.open` checks what is drawn from the
    held recordings; the referenced ones are checked by `figo.check`.
13. **The Python model** takes lists and keeps tuples; an optional list
    (`decorations`, `headerStyle`, `cellStyles`, `columnFormats`) is
    written only when it holds something, a required one always. numpy
    integers are refused (not JSON integers); numpy floats are floats.
14. **A figure is one thing** (owner, 2026-12-19): one or more `panels`,
    one `table`, or one `map`, never two of them; `table` and `map` are
    single objects, not lists. A report that shows a table beside a plot
    makes two figures.
15. **A map's GeoJSON layers** (owner, 2026-12-19): `layers` of kind
    `geoJson`, each naming a `maps/<name>.geojson` the package holds, with
    limelight's `fill`, `stroke` and `alpha` and their defaults. A map may
    be layers alone. A GeoJSON file is checked as JSON whose top-level
    `type` is GeoJSON's; its geometry is not checked further, and `null`
    (which GeoJSON uses) is allowed in it.
16. **Line widths** default to 1.5 points for lines and spans alike.
