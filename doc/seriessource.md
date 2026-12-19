# seriessource: one specification for recorded data

The reference: every form, rule and call. Why a rule is as it is, where
that is not plain, is in [seriessource-decisions.md](seriessource-decisions.md);
section 14's questions are open.

## 1. What it is for

lightspeed, timeseries.basis, limelight and pfig read recorded data. Each
names its data by **one specification**: a JSON form, kept in `.ssrec`
files, that says which files hold which arrays and what they mean. It reads
data **from the files as they are, with no intermediate write**
(requirement 1).

## 2. What it is not

- **Not a plotting or analysis library.** No pyramids, windows or statistics.
- **Not a package format.** limelight's packages (`.limelight`, `.llds`,
  `.pfig` and their folder and `.local` forms) stay limelight's: containers
  that hold specs and the files they name.
- **Not the live stream of rolling-series.md**, which is samples appended in
  memory by the process that draws them.

## 3. Requirements

1. **Specify, never convert.** HDF5, `.npy`, raw binary and CSV files are read
   where they are. **Reading a spec writes nothing**; a cache may only make
   reads faster.
2. **Same values, or raise.** Reading a spec gives the same values every time,
   or raises `SourceChangedError`. Never different values without saying so
   (section 6).
3. **Nothing lost.** Every feature of limelight's sources is expressible.
4. **CSV: many columns in one pass.**
5. **From scratch or incremental.** A folder of files that grows can be read
   whole, or for only what is new; reading in increments, however they fall,
   gives the same rows as reading once.
6. **One form per object.** Every object has exactly one JSON form, read back
   to an equal object. Tests check it.
7. **Identity.** Every array and every spec can say what it is, so caches
   built from it (lightspeed pyramids, timeseries.basis stored results,
   limelight's packages) are found again and thrown away when stale.
8. **Several processes** can read, scan and follow the same files at once.
9. **Few dependencies.** numpy and filelock; h5py for HDF5, as an extra.

## 4. Three levels

| Level | Python | Says | Names files by |
|---|---|---|---|
| 1 | `ArraySpec` | how to pull one 1-D array out of a file | exact paths or URLs |
| 2 | `RecordingSpec` | tables of named, typed columns, each table ordered along an optional x column, in parts | exact paths or URLs, through level-1 specs |
| 3 | `RecordingSpecTemplate` | how to scan a folder and produce a `RecordingSpec` | patterns |

Each is a value: made once, never changed. Opening one
gives a reader; the spec itself is only a description. **The state of an
incremental read is a `RecordingSpec`**: the spec of what was read.

lightspeed, timeseries.basis and limelight all take a `RecordingSpec` as their
input, never a format-specific source.

**One word for a directory: "folder"**, in all three packages' names and
prose: `ss.user_cache_folder()`, `ss.downloads.folder()`, lightspeed's
`cache_folder=` and `$LIGHTSPEED_CACHE_FOLDER`.

**In Python, the fields that name a thing are positional and the rest are
keywords**, as pfig's model is: `ss.Column("force", "double", unit="N")`,
`ss.Table("fast", columns=[...], parts=[...], x="time")`,
`ss.Hdf5("run.h5", "/force", column=2)`. `ss.Column("force", "double", "N")`
is a `TypeError`, so a value cannot land in the wrong field.

### 4.1 Rules for every JSON form

- **Tagged.** Every object that is one of several kinds has a `"kind"` field,
  as language-v2.md plans for limelight: `{"kind": "hdf5", ...}`. Documents
  are tagged too: `{"kind": "recording"}`, `{"kind": "template"}`,
  `{"kind": "followerState"}`. No form is recognised by which fields it
  happens to have, and no field takes values of two JSON types.
- **camelCase** field names, as limelight's: `sizeBytes`, `rowCount`.
- **Optional means left out.** A field is given or left out; `null` is never
  a value, and a reader refuses it. `to_json()` writes
  only what was set, never a default it filled in.
- **Strict text.** Every document is read by `ss.read_json(data, where)`,
  which pfig's `spec.json` is read by too. It refuses text that is not UTF-8,
  a byte order mark, a key given twice in one object, `null`, `NaN` and
  `Infinity` (and a number too large to be a finite float), an integer beyond
  ±(2^53 − 1) and a string holding a lone surrogate, as an `ss.JsonError` (a
  `SpecError`) naming the place in the document (`error.place`, such as
  `tables[0].name`).
- **One writer.** Every document is written by `ss.write_json(value)`, which
  writes pfig's `spec.json` too: keys sorted, a two-space indent, UTF-8 not
  escaped, a final newline; a float in the shortest form that reads back
  exactly, a whole one (within ±(2^53 − 1)) as an integer. It refuses what
  `read_json` would (ValueError; TypeError for what is not JSON), so what it
  writes reads back as the same value, and one value is always the same
  bytes.
- **Paths** are relative to the folder of the document the spec is in, always
  (a `.ssrec` inside a package included: there is no package-root rule), or
  absolute, written with `/` on every system. A spec stored inside a data
  file names that file as `{"kind": "self"}`, so the file can be renamed or
  moved.
- **Confinement**. `ss.load(path, confine=True)` refuses, with
  `SpecError` when loaded, an absolute path, a path with `..` that leaves the
  document's folder, and a network path (`//host`, `\\host`, any `scheme:`);
  and when an array is opened, a path that leads outside through a link
  (resolved), or that is not a regular file. With `confine="checked"`, a
  path outside is allowed only for an array with block checks. Packages, GUI
  tools and anything reading a document it did not write use `confine`; a
  script's own documents need not. A zip is never read in place: it is
  extracted whole, keeping its layout, and the spec read from there.
- **`"seriessource": 1`** heads every document: the version of the forms.
- **Exact numbers.** Moments are ISO 8601 text to the nanosecond; steps and
  durations are a whole number, a fraction or a decimal with a unit (`"1 ms"`,
  `"1/3 s"`, `"0.001 s"`), read as exact fractions, never floats. Integers
  (codes, counts, offsets) are JSON integers, and one beyond ±(2^53 − 1) is a
  `SpecError`, since not every JSON reader holds it exactly. A spec holds no JSON floats: `regularFloat`'s `start` and
  `step` are decimal strings.
- **Canonical form** for hashing: RFC 8785 (JSON Canonicalization Scheme),
  which fixes key order and number formatting across languages; with the rule
  above, every number in a spec is exact in it.

### 4.2 Errors

Every error is a `seriessource.Error`:

| Error | Raised when |
|---|---|
| `SpecError` | the spec is malformed or inconsistent |
| `JsonError` (a `SpecError`) | `ss.read_json` refused a document's text (4.1) |
| `SourceMissingError` | a file is not there, or a remote file is not downloaded |
| `SourceChangedError` | a file is not what the spec says (section 6) |
| `SourceRewrittenError` (a `SourceChangedError`) | a template's promise was broken (section 11.2) |
| `RowsLostError` | rows a follower had not reached were dropped (section 10) |
| `FollowerConflictError` | a follower's state was changed by another process (section 11.1) |

A CSV cell that does not parse as its column's type, or a record that does
not fit, is a `SourceChangedError`: the file does not hold
what the spec says it does.

A file that cannot be read (no permission, a folder) is `SourceMissingError`;
one that fails while being read is `SourceChangedError`.

**The rule.** Bad data, specs or files raise seriessource's own errors;
bad arguments raise Python's.

- **`SpecError`: anything that describes a spec**, however it is made: by
  a constructor (`ss.Table`, `ss.Column`, `ss.Part`...), from JSON, by a
  helper, or by the writer's `out.table` and `out.image`. Its tables,
  columns, x, parts, ranges, images and status codes, and a field of the
  wrong type. One rule raises one class whichever way the spec is made:
  "column names are unique across a recording" is a `SpecError` from
  `ss.RecordingSpec` and from `out.table` alike.
- **`SourceMissingError`, `SourceChangedError` and the rest**: files, and the
  values in them.
- **`ValueError`, `TypeError`, `IndexError`: the call itself is wrong**, as
  any Python call would raise: rows or positions outside an array, a writer
  used out of order (closed, writing a table not declared, `out.spec`
  before closing), values given to `out.write` that its columns cannot
  hold, and options that are not part of a spec (`ss.EveryRows`,
  `ss.Every`, `ss.Hdf5Options`, `ss.CsvOptions`, `overwrite=`).

Every `ss.Error` raised opening or reading one of a recording's arrays
(its values, their checks, categories, status codes and time order, and
its `identity()`) carries that array's level-1 spec as `error.array`, so a
caller can say which file to fix; otherwise `error.array` is None.

### 4.3 File extensions

Each kind of saved document has its own extension, with
JSON inside, so a GUI can offer the right files in an open dialog and a
system can link each kind to a tool:

| Extension | Holds | `kind` |
|---|---|---|
| `.ssrec` | a `RecordingSpec` (level 2) | `"recording"` |
| `.sstemplate` | a `RecordingSpecTemplate` (level 3) | `"template"` |
| `.ssfollow` | a follower's state (section 11.1) | `"followerState"` |
| `.h5`, `.hdf5` | an HDF5 file holding its own spec (`/seriessource.json`, section 12.1) | `"recording"` |

One extension, not `.ssrec.json`: systems choose a file's program by its last
extension. Inside a limelight package each recording is an `.ssrec` beside
its files: packages add no format for data. `save` refuses any other name, `follow` a state path not ending in
`.ssfollow`, and loading refuses a name that is not one of these, or a
document whose `kind` is not the one its name says. `ss.load(path, *,
confine=False)` gives a `RecordingSpec`, from an `.ssrec`, an `.ssfollow` (its
spec) or an `.h5`; `ss.load_template(path, *, confine=False)` gives a
`RecordingSpecTemplate` from an `.sstemplate`. Each refuses the other's
files with a `SpecError` that names the right one. Level 1 has no saved document of
its own yet: an `ArraySpec` is saved within a recording.

## 5. Level 1: `ArraySpec`

### 5.1 Files

Every level-1 spec names a file:

| Python | JSON | Meaning |
|---|---|---|
| `"run.h5"` or `ss.Path("run.h5")` | `{"kind": "path", "path": "run.h5"}` | a file on this computer |
| `ss.Url("https://...", sha256=..., size_bytes=...)` | `{"kind": "url", "url": "https://...", "sha256": "...", "sizeBytes": 1048576}` | downloaded when needed; `sha256` and `sizeBytes` required |
| `ss.SELF` | `{"kind": "self"}` | the file the spec is stored in (section 12.1) |

- A URL must be `https`, with a host and no user name or password.
  seriessource downloads it (section 5.5), for every tool: limelight keeps
  only its windows.
- A local file is checked by blocks (section 6), never by a whole-file hash,
  which would mean reading the whole file at every open.
- A package's bundled and remote files are `path` or `url`.

### 5.2 Kinds

| Kind | Python | Fields (optional in *italics*) |
|---|---|---|
| `hdf5` | `ss.Hdf5(file, "/x")` | `file`, `dataset`; *`column`* (of a 2-D dataset), *`field`* (of a compound dataset), *`rows`*, *`check`* |
| `npy` | `ss.Npy(file)` | `file` (1-D, any byte order, not `object`); *`rows`*, *`check`* |
| `raw` | `ss.Raw(file, dtype="<f4")` | `file`, `dtype` (a plain numeric numpy type, with its byte order); *`offset`* (bytes before the first value, default 0), *`stride`* (bytes from one value's start to the next's, default the item size), *`rows`*, *`check`* |
| `csv` | `ss.Csv(file, "Force (N)")` | `file`, and `column` (a header name) or `columnNumber` (from 0, for a file without a header); *`format`*, *`bytes`*, *`check`* |

An array in memory is not a spec: write it with `RecordingWriter` (section 12)
first. A level-1 spec's JSON is a fragment of a document, not a document.

- **`rows: [start, end]`** takes those rows. Rows past the array's length
  raise. Left out, all of them.
- **A raw file** holds `(size − offset + stride − itemsize) // stride` values
  (none if that is negative); `stride` less than the item size raises. A last
  value whose bytes are not all there is not a row.
- **`bytes: [start, end]`** (CSV) takes the records in that byte range. `end` is
  just after a record's line end. `start` is confirmed to begin a record by
  parsing from the start of the block holding it (which is read and hashed
  anyway), or, without a check, from the end of the header; a range that is
  not on record boundaries raises. So a follower's increment may start
  anywhere a record does.
- **Without `bytes`**, a CSV is read from the end of its header to the end of
  the file. A last record without its line end is a row, except while a
  template with `updates: "append"` is scanning it (section 9). This is the
  only rule for it. An extent that ends with such a record may have caught it
  half-written, so its file must not grow: any growth raises, where an extent ending with a line end may grow.
- **The extent.** An array with `rows` or `bytes` has a fixed extent: rows
  added to its file after that end are not part of it (section 6.3).
  `checked()`, scans and `RecordingWriter` always write the extent.
- **A column's type** is the level-2 column's `dtype` (section 7.1). Opened on
  its own, a level-1 array gives what the file holds: numbers as stored,
  booleans as `uint8`, strings as strings (section 6.5).

### 5.3 Data types

The column types are limelight's `DataType`:
`text | category | integer | natural | double | boolean | date | datetime | calendarPeriod`.
In a CSV, the column's `dtype` says how to parse the text:

| `dtype` | CSV text | An empty cell |
|---|---|---|
| `double` | a decimal number with an optional exponent (`format.decimal` may be `,`), or `inf`, `-inf`, `nan` in any case; nothing else | NaN |
| `integer`, `natural` | a whole number | raises, unless the column is `nullable`: then the column is read as float64 with NaN, and a value beyond ±2^53 raises, since float64 cannot hold it exactly |
| `boolean` | `true` / `false`, in any case | raises, unless `nullable`: then read as float64 1, 0 and NaN |
| `text`, `category` | as it is; a quoted `""` is empty text. A category column with `categories` holds whole-number codes | raises, unless `nullable`: then `None` (codes: float64 with NaN) |
| `date` | ISO 8601 date | raises, unless `nullable` |
| `datetime` | ISO 8601 date and time **with** `Z` or an offset; without one, raises (a clock time with no zone is not a moment) | raises, unless `nullable` |
| `calendarPeriod` | an ISO period: `2024-01-15`, `2024-W03`, `2024-01`, `2024-Q1`, `2024` (section 7.2) | raises, unless `nullable` |

A cell that does not parse raises, naming the file, line and column.

In binary files, each type is stored as the table in section 7.1 says
("Column types"), which also says what every column gives, whatever its file.

An `ArraySource` gives numbers: a category column with `categories` gives
its codes, and the column (not the reader) holds their labels (section 7.1).
Text, calendar-period, and category columns held as text are read as strings
(an object dtype), never as codes, since codes numbered by first
appearance would differ with what was read first.

### 5.4 CSV format

`"format"` (optional) is one object: `delimiter` (default `,`), `quote`
(default `"`), `encoding` (`utf-8`, the default, or another that keeps ASCII
bytes as they are, such as `latin-1`; others raise, because records are found
by their bytes), `decimal` (default `.`), `skipLines` (lines before the
header), `header` (default `true`), `skipAfterHeader` (lines after it, such as
a row of units), and `missing` (the text that means no value, default empty).
A UTF-8 byte-order mark is skipped. A header with a name twice raises if that
name is asked for. A record with fewer fields than the header raises.

### 5.5 Downloads

seriessource fetches every `url` file; a GUI keeps only its windows.

- **One folder.** `$SERIESSOURCE_DOWNLOADS`, else
  `seriessource/downloads/` in the user's cache folder, `ss.user_cache_folder()`
  (`%LOCALAPPDATA%` on Windows, `~/Library/Caches` on macOS,
  `$XDG_CACHE_HOME` or `~/.cache` elsewhere; lightspeed's pyramids go in its
  `lightspeed/`), as `<sha256>` (no extension), with
  `<sha256>.part` and `<sha256>.lock` while one is in progress, shared by
  every tool on the computer. `ss.downloads.delete_all()` empties it of what
  seriessource put there.
- **Trust.** A download is kept only if it is exactly the declared size and
  SHA-256, hashed as it arrives. A kept copy is then trusted by its size; its
  values are checked block by block as read (section 6), never hashed whole
  again. A `url` array without block checks is hashed whole once per process
  before use.
- **Hosts** are allowed, blocked or undecided. Decisions persist in the
  user's config folder (`seriessource/hosts.json`), read only from there,
  and are changed with `ss.downloads.decide(host, "allow" | "block" | None)`.
  A blocked host is never contacted. `https` only, no user name or password,
  every redirect `https`, never to a blocked host.
- **One way to reach them: `ss.downloads`**, with `mode()`, `decide()`,
  `decisions()`, `fetch()`, `folder()`, `delete_all()` and `MAX_TRIES`; a
  file says itself whether it is there (`url.downloaded()`).
- **Modes**, for the process (`ss.downloads.mode(mode)`): `"auto"` (default:
  scripts just work) fetches from an allowed or undecided host when an array
  is opened; `"allowed"` only from allowed hosts; `"never"` fetches nothing
  while reading and raises `NotDownloaded`. GUIs use `"never"`, so reading
  never blocks or prompts.
- **Fetching on purpose.** `ss.downloads.fetch(urls, *, progress=None, cancelled=None,
  on_wait=None)` downloads in the calling thread (a GUI calls it from a
  worker): `progress(url, done, total)`; `cancelled()` polled between 1 MB
  chunks; `on_wait(url, seconds, attempt)` on `429`/`503` with
  `Retry-After` (at most 120 s each, 3 tries). `spec.urls()` lists a spec's
  `url` files with sizes and hosts, for a consent dialog.
- **Errors**, all `SourceMissingError` unless said: `NotDownloaded(url,
  size_bytes, host)`, the "not downloaded" state; `DownloadRefused(url,
  reason)` for a blocked or undecided host; `NeedsSignIn(url, plan)`;
  `NoAccess(url, status)` for 403 or 404; `RetryLater(url, seconds)`;
  `DownloadCancelled`; and `SourceChangedError` for wrong bytes or `409`.
- **Sign-in** (the extra `seriessource[signin]`: `keyring`,
  `publicsuffixlist`), moved from limelight's `remote_auth.py` with its rules
  unchanged: a `401` with a Bearer challenge from the file's own origin
  (never a redirect target); protected-resource metadata (RFC 9728) from that
  origin; an authorization server on the resource's registrable domain; the
  device flow (RFC 8628) for that resource only (RFC 8707); a token sent only
  to URLs its resource covers, as an unredirected header, again only on
  same-origin redirects; renewal on `invalid_token`; revocation on sign-out
  (RFC 7009). `ss.signin.start(plan)` gives the code and verification URL,
  `ss.signin.poll(device, cancelled=)` a token, and `ss.signin.store()` the
  token store (the keychain when remembered, else memory; never a file).
  `$SERIESSOURCE_BEARER_TOKEN` and `$SERIESSOURCE_BEARER_RESOURCE` give a
  token to scripts. Without the extra, `NeedsSignIn` says to install it.
  seriessource has no GUI and calls nothing interactive: a GUI catches
  `NeedsSignIn`, shows its own dialog around `start` and `poll`, and fetches
  again.
- **Signatures and verify.** Every `url` array in a signed spec has block
  checks (7.5), so a signature is checked without downloading. `LL verify`
  reports a `url` file not downloaded as `UNCHECKED <url>: not downloaded`;
  `LL verify --download` fetches it and runs `spec.verify()`.

### 5.6 Two-dimensional arrays: `Array2D`

| Want | Is |
|---|---|
| a 2-D image, a map, a matrix | an `image` of the recording, axes positions or ranges |
| a spectrogram of a recording | an `image`: rows frequency (centres or edges), columns time (a `datetime` range), so it shares a time axis with the recording's tables in a plot |
| a stack of frames, a volume, a spectrogram of days or one still growing | not covered (section 14) |
| a multichannel recording | as now: one column per channel |

An **`Array2D`** is a level-1 spec of one 2-D array in one file: the whole
array, never part of it, never growing. It is a separate spec from
`ArraySpec`: an `ArraySource` stays 1-D, and nothing taking one takes an
`Array2D`.

| Kind | Python | Fields (optional in *italics*) |
|---|---|---|
| `hdf5` | `ss.Array2D.hdf5(file, "/image")` | `file`, `dataset` (exactly 2-D); *`shape`*, *`check`* |
| `npy` | `ss.Array2D.npy(file)` | `file` (exactly 2-D, C order); *`shape`*, *`check`* |
| `raw` | `ss.Array2D.raw(file, dtype="<u2", shape=(480, 640), offset=512)` | `file`, `dtype` (with its byte order), `shape`; *`offset`* (bytes before the first value, default 0), *`check`* |
| `image` | `ss.Array2D.image(file)`, `ss.Array2D.image(file, channel="R")` | `file` (a PNG, TIFF or JPEG image); *`channel`* (one of several), *`shape`*, *`check`* |

```json
{"kind": "npy", "file": {"kind": "path", "path": "map.npy"}, "shape": [300, 400],
 "check": {"kind": "blocks", "dtype": "f8",
           "blocks": [{"values": 65536, "sha256": "9e1f…"}, {"values": 54464, "sha256": "c07b…"}]}}

{"kind": "raw", "file": {"kind": "path", "path": "frame.bin"}, "dtype": "<u2",
 "shape": [480, 640], "offset": 512}

{"kind": "image", "file": {"kind": "path", "path": "photo.png"}, "channel": "G"}
```

- **`shape`** is `[rows, columns]`: the file's, in C order (row by row,
  each row's values together). An HDF5 or `.npy` file says it, and a given
  `shape` that differs raises when opened (`SourceChangedError`), as a
  changed `dtype` does; `checked()` always writes it. A raw file needs it.
  A shape with a zero, or of 2^53 values or more, is a `SpecError`.
- **Types**: numbers and booleans, stored as `f4`, `f8`, `i1`... `i8`,
  `u1`... `u8`, `b1`. Strings, enums, compound datasets and other ranks
  raise when opened, the last saying the rank found (a 1-D dataset is a
  column: `ss.Hdf5`).
- **Fortran order** is not a field. An `.npy` written in Fortran order
  raises, saying to save `np.ascontiguousarray(a)`, or to describe the file
  as `raw` with its shape reversed: a raw file written in Fortran order *is*
  the C-order array of the reversed shape (its transpose), and is described
  as that. One layout, no `order` to get wrong.
- **Raw**: the values are packed, row after row, from `offset`; there is no
  `stride`. A file shorter than `offset + rows × columns × itemsize` raises;
  bytes after the array are not part of it (a FITS file's padding).
- **Image files** (`image`): PNG, TIFF and JPEG, told by their content, decoded
  with Pillow, an optional extra (`seriessource[images]`, `Pillow>=10`),
  so requirement 9 holds for everyone else. An image is decoded whole when
  opened (a compressed file cannot be read a region at a time) and held
  while it is open.
  - **One channel.** Single-channel images (Pillow's modes `1`, `L`,
    `I;16` and its byte orders, `I`, `F`) load as a 2-D array of their
    natural type: `b1`, `u1`, `u2`, `i4`, `f4`. **Row 0 is the top of the
    image**, as Pillow and every viewer store it; which way up it is drawn
    is the artist's (an axis's range stepping down, or `inverted`).
  - **Several channels** (`RGB`, `RGBA`, `LA`, `CMYK`...) are refused
    unless `channel` names one by Pillow's name for it (`"R"`, `"G"`,
    `"B"`, `"A"`, `"L"`...), read as `u1`: no colour conversion is ever
    guessed. `channel` on a single-channel image is refused, as is one the
    image has not.
  - **Refused** (`SourceChangedError`, when opened): palette images (`P`,
    `PA`: their pixels are indexes, not values); several frames (a
    multi-page TIFF, an animated PNG); colour of more than 8 bits a sample,
    which Pillow would narrow to 8; unsigned 32-bit samples, which Pillow
    would read as signed; any other format.
  - **Decompression bombs**: Pillow's own limit is relied on
    (`PIL.Image.MAX_IMAGE_PIXELS`, about 89 M pixels: a warning past it,
    and past twice it Pillow refuses, raised as a `SourceChangedError`).
  - An uncompressed single-strip TIFF or a FITS image may also be `raw`
    with an `offset`.
- **Files** (5.1) are as for any spec: `path`, `url` or `self`, and
  `files()`, `relocated()`, `ss.bundle`, confinement and signing cover an
  `Array2D` as they cover an `ArraySpec`.

**Checks** are 6.1's, counting **values** instead of rows: block k holds
values `65536·k` to `65536·(k+1)` of the array in C order, the last block
shorter. Each value is hashed as little-endian bytes of its type, booleans
one byte, so compression, chunking and byte order never change a check, and
an image's blocks are exactly those of its values flattened into a 1-D
array. The check has no `firstBlock` (it is always 0: the array is whole)
and its blocks say `values`, not `rows`, in its JSON form. In Python it is
the column's `ss.BlockCheck`, from block 0, its blocks' `rows` counting
values. A 4,096 × 4,096 image is 256 blocks, about 25 kB of
check. A file that has changed shape raises when opened, before any block
is read. An image file's check is of its **decoded values**, not its
bytes: an image saved again with other compression, or as a TIFF instead
of a PNG, still verifies, and its blocks are those of the same values in
an `.npy` or HDF5 file. A JPEG decodes lossily, and decoders of other
versions may decode it differently: a check made with one then fails with
another (`SourceChangedError`), rather than reading other values silently.

**Reading**:

```python
spec = ss.Array2D.npy("map.npy").checked()
with spec.open() as image:                         # an Array2DReader
    image.shape                                    # (300, 400)
    image.dtype                                    # float64: as stored
    image.read()                                   # the whole array
    image.read(rows=slice(100, 200), columns=slice(0, 50))    # shape (100, 50)
with spec.open("double") as image:                 # a column type (7.1), cell by cell
    ...
```

- **`read(rows=, columns=)`** takes slices of step 1 (or `None`, all);
  negative numbers count from the end, as in numpy; a step, or a slice past
  the array's edge, raises (`TypeError`, `IndexError`): never clipped.
- **What is verified**: every block a read touches. `rows` are cheap; a
  narrow `columns` slice still reads whole rows (a column of a 4,096-wide
  image reads every block). Verified blocks are kept within 32 MB (6.2).
- **`open(dtype)`** converts as 7.1's table does, for `double`, `integer`,
  `natural`, `boolean` and `category`; other types raise.
- **Identity** (7.5): its kind, file selection (dataset), `shape`, `dtype`
  and blocks, as for a 1-D array; unchecked, its stat.


## 6. Checks

A check says what an array held when the spec was made. Requirement 2 rests
on them.

### 6.1 Blocks

A checked array has a `blocks` check. Block k holds the array's rows
`65536·k` to `65536·(k+1)`, counted from the first row of the file's data (not
of a `rows` or `bytes` range, so every range of one file shares its whole
blocks). The last block ends where the extent ends, so it may be shorter, and
the same rows always give the same check, whatever follows them in the file.
While a file grows the last block is re-hashed as rows arrive, and earlier
blocks never change. Blocks are never joined or regrouped, so the same data
always has the same blocks, however it was read or scanned.

```json
"check": {"kind": "blocks", "dtype": "f4", "firstBlock": 0,
          "blocks": [{"rows": 65536, "sha256": "9e1f…"},
                     {"rows": 65536, "sha256": "c07b…"}]}
```

- **`blocks`** lists every block the array's extent overlaps, whole, from block
  number `firstBlock`, which must be the block holding the extent's first row
  (else `SpecError`).
- **CSV blocks** also give `end`, the byte offset where each ends, and the check
  gives `firstStart`, where block `firstBlock` begins: they make the blocks a
  row index (6.4). Binary blocks need neither: their rows say where they are.
  A CSV check has no `dtype`: its blocks hash bytes, and the column's type is
  how they are parsed.

```json
"check": {"kind": "blocks", "firstBlock": 0, "firstStart": 17,
          "header": "4be0…",
          "blocks": [{"rows": 65536, "end": 2621457, "sha256": "71c2…"},
                     {"rows": 1200, "end": 2669457, "sha256": "0d9a…"}]}
```
- **`sha256`** of a CSV block is over the bytes of its records. Of a binary
  block, over the **values the array selects** (one column of a 2-D dataset,
  one field of a compound one, one column of interleaved raw bytes), each as
  little-endian bytes of its type; booleans one byte each; strings UTF-8, each
  after its length as 4 little-endian bytes, with a fixed-length string's
  trailing NULs removed first. So compression, chunking, byte order and
  string storage do not change a check.
- **`dtype`** (binary): the values' type, without byte order: `f4`, `f8`, `i1`…
  `i8`, `u1`… `u8`, `b1` (boolean), `str` (any string). (HDF5 enums are not
  supported yet, section 7.1.) A file whose values now have another type raises.
- **`header`** (CSV): SHA-256 of the bytes before the first record.
- **Shared checks.** CSV columns of one part that come from the same file,
  format and range share their blocks: the first carries the check and the
  others say `"check": {"kind": "sameAs", "column": "x"}`, naming the
  array of a column of the same part that carries the group's blocks check,
  or `{"kind": "sameAs", "status": "x"}` naming a status array, for a file
  of status codes alone (no chains; a different file, format or range is a
  `SpecError`). Allowed in `arrays` and `status`; a level-2 form only,
  resolved to that array's check when read. The first array of a group, in
  the order data columns in column order, then status arrays in column
  order, carries the check; `to_json` always writes `sameAs` for the rest,
  formats compared resolved, and reading refuses a check that repeats an
  earlier one; a group mixing checked and unchecked arrays is a `SpecError`
 .
- **Size:** about 100 bytes a block, 1.5 KB per million rows of a file.

### 6.2 When checks are verified

Every block, when it is read, before any of its values are given out.
Reading a few rows reads and checks their block (65,536 rows), not the whole
array. A block that does not match raises `SourceChangedError`. A reader keeps
the blocks it verified most recently in memory (up to 32 MB, at least one) and
gives later reads of them from
there, never from a fresh read of the file: a file's times move in coarse
ticks, so a same-size rewrite can leave them unchanged. Scattered reads (timeseries.basis `resample_to`) cost one hash
per block while it is kept. Every read also checks it got all the rows it
asked for.

So a checked spec gives its values or raises: there is no moment at which a
changed byte is handed out.

### 6.3 Every open, and without a check

Every file has its size, modification time, change time (`ctime`, which
`touch -r` and `rsync -t` cannot set) and inode recorded when it is opened,
**before** any hashing, and compared again once the file is open, before
each read and, without a check, after it. (On Windows, `ctime` is the creation time, and on FAT and SMB the
inode may be 0, so the comparison is weaker there.)

- **An array with an extent** (`rows` or `bytes`, section 5.2): its file may
  grow, but must keep its inode and still hold the extent: a raw file
  `size ≥ offset + (end − 1) × stride + itemsize`, an `.npy` file a shape of at
  least `end`, an HDF5 dataset at least `end` rows, a CSV file
  `size ≥ end`. Otherwise it raises.
- **An array without an extent**: any change raises.
- **HDF5**: any change raises, extent or not: h5py keeps a file's metadata as
  it was when opened, so it would not see the file grow (section 14). A
  dataset whose data is in other files (external storage, a virtual dataset,
  an external link) is refused, since those files are not watched.

Without a check, that is all: two opens can give different values, so it is
meant for files that are finished. A binary file rewritten in place to the
same size is caught only by a check. `checked()` (on a level-1 spec or a
whole recording) reads the files once and returns the spec with block checks
and extents. Specs made by a scan or by `RecordingWriter` always have them;
a signed spec must (section 7.5).

### 6.4 The blocks are also the CSV row index

A block's `end` says where its rows end in the file, so `read(i, j)` on
a checked CSV seeks to the block holding row `i` and parses at most 65,535
rows it does not return. No first pass is needed to find rows, in any
process. An unchecked CSV builds the same index in memory on its first pass.

### 6.5 Reading one

```python
force = ss.Csv("trial-07.csv", "Force (N)")
with force.open("double") as array:  # an ArraySource
    array.length
    array.read(0, 1000)
    array.iter_blocks(65536)
with force.open() as text:           # an object dtype: the cells as written
    text.read(0, 10)
```

An array opens as what its file holds (a CSV column as strings), or, given
a column type, `spec.open(dtype, nullable=)`, as section 7.1's "Column
types" says a column of that type gives it; level 2 opens each array so.

`ArraySource` (`length`, `dtype`, `read(start, stop)`, `iter_blocks`, `close`) is
the protocol lightspeed reads. seriessource imports h5py only to read HDF5
(an extra). A column of strings is an `ArraySource` of object dtype. A
reader's `identity()` is its array's identity as hex (section 7.5), and a
recording's is its `dataSha256`. Identity is a separate protocol, `IdentifiedArray` (`identity()`), because
arrays held in memory have no identity.

## 7. Level 2: `RecordingSpec`

### 7.1 Shape

```json
{"seriessource": 1,
 "kind": "recording",
 "id": "rig",
 "title": "Rig, 18 December",
 "provenance": {"origin": "Lab 2", "releaseDate": "2026-12-18", "url": "https://..."},
 "statusCodes": [{"code": 0, "meaning": "valid", "label": "ok"},
                 {"code": 9, "meaning": "absent", "label": "dropped", "marker": "cross", "color": "red"}],
 "tables": [
   {"name": "fast",
    "x": "time",
    "columns": [{"name": "time", "dtype": "datetime"},
                {"name": "x", "dtype": "double", "unit": "mm"},
                {"name": "force", "dtype": "double", "unit": "N", "label": "Force"}],
    "parts": [{"arrays": {"time": {"kind": "range", "start": "2026-12-18T09:00:00Z", "step": "1 ms"},
                          "x": {"kind": "hdf5", "file": {"kind": "path", "path": "run.h5"}, "dataset": "/x"},
                          "force": {"kind": "hdf5", "file": {"kind": "path", "path": "run.h5"}, "dataset": "/force"}},
               "status": {"force": {"kind": "hdf5", "file": {"kind": "path", "path": "run.h5"}, "dataset": "/force_status"}}}]}],
 "signatures": []}
```

| Field | Meaning | From |
|---|---|---|
| `id` | the recording's name; limelight references are `id['column']`. It matches `[A-Za-z0-9][A-Za-z0-9._-]*` and is not `.` or `..`, so `<id>.ssrec` is never a path | limelight |
| `title`, `provenance`, `signatures` | optional; as limelight's | limelight |
| `statusCodes` | what status codes mean, for every column of every table | limelight |
| `tables` | at least one | both |

**A table** is columns whose rows go together, as a limelight source is:
`name`, `x` (optional: the name of one of its columns, what its rows are
ordered along, section 7.2), `gapOver` (optional, 7.2), `columns` (in order:
limelight's `ArraySchema`, `name`, `dtype`, and optional `label`, `unit`,
`description`, `nullable`, default false; a calendar column's `timeZone` and
`renderAnchor`, 7.2), `parts`, and `firstPosition` (optional, section 7.3).
Python: `ss.Table(name, *, columns, parts=(), x=, gap_over=, first_position=)`.
`spec.tables`, `spec.images` and a table's `columns` are tuples found by
name as well as by place (`spec.tables["fast"]`, `table.columns["force"]`);
`spec.table_of("x", "force")` is the one table holding every column named
(a `SpecError` naming the tables when they are in more than one), and
`spec.column(name)` a column. `table.row_count` is the sum of its parts'
`row_count`, or None when one is not known. `spec.is_checked` says whether every
array (of its tables and images) has block checks and an extent;
`spec.require_checked(why)` raises a `SpecError` saying which has none.
Column names are unique across the recording, so a reference names a column
without its table: two tables each with an x column of times name them
apart (`"time_fast"`, `"time_slow"`). A recording sampled at two rates has
two tables, each with its own x.

**Categories as integers**. Data often gives a category
as a number: `3` means "running". A `category` column may list what its codes
mean:

```json
{"name": "state", "dtype": "category",
 "categories": [{"code": 0, "label": "idle"},
                {"code": 3, "label": "running"},
                {"code": 7, "label": "fault"}]}
```

- The column's arrays are any integers: HDF5, `.npy`, raw, or a CSV column of
  whole numbers. Nothing in the file changes.
- Codes need not be consecutive; the order listed is the order categories are
  shown in.
- A code not listed raises when read, naming the code and the row.
- With `categories`, the column always holds codes: a CSV column is read as
  whole numbers, never matched against the labels.
- Without `categories`, a CSV category column is text, read as strings; a
  binary one is integer codes, each named by its number (trial numbers). The
  type never depends on what the cells hold.
- Labels belong to the column (`table.columns["state"].categories`), not to
  readers: nothing scans a column to find them.
- HDF5 enum datasets are not supported yet: opening one
  raises, saying to give `categories` over a plain integer dataset.
- Status codes (section 7.6) are the same idea for whether a row is good.

**Column types**. What each column type
gives, from each kind of file, and how the writer stores it. Level 1 gives
values as the file holds them; level 2 converts each block to the column's
type, so a column gives the same type and values whatever its file: always
float64 for `double` and int64 for `integer` and `natural`, widened exactly
a block at a time, whatever width the file stores. A
file holding a type not listed raises when opened; a value that breaks a
rule raises when read (`SourceChangedError`, naming the row). Level 1 does
the conversion: `spec.open(dtype, nullable=)` for every kind of file.

| `dtype` | Gives | From binary | From CSV |
|---|---|---|---|
| `double` | float64 | float32 or float64 only; integers raise | a number; empty is NaN |
| `integer` | int64 | any integer type; a uint64 above 2^63 − 1 raises | a whole number |
| `natural` | int64 | any integer type; a negative raises | a whole number from 0 |
| `boolean` | uint8 0 or 1 | bool or uint8; anything but 0 and 1 raises | `true` / `false` |
| `datetime` | `datetime64[ns]` | int64 nanoseconds since 1970-01-01T00:00:00Z | ISO 8601 with a zone |
| `date` | `datetime64[D]` | int32 days since 1970-01-01 | ISO 8601 date |
| `category` with `categories` | int64 codes | any integer type; a code not listed raises | a whole number, listed |
| `category` without | int64 codes (binary) or strings (CSV) | any integer type | text |
| `text` | strings | HDF5 strings | text |
| `calendarPeriod` | strings | HDF5 strings, each a period that exists | a period that exists |

With `nullable`, a column may have rows with no value: `double` gives NaN,
as it always may, so `nullable` changes nothing for it and is left out of
its identity; `integer`, `natural`, `boolean` and categories held as codes
give float64 with NaN, stored in binary files as float32 or float64 (each
value checked to be whole, or 0 or 1, and within ±2^53); `date` and `datetime` give NaT,
stored as the integer type's minimum; columns of strings (`text`,
`calendarPeriod`, a CSV `category` without `categories`) give `None`. In
HDF5 an empty string is `None` only in a nullable column, so a nullable HDF5
text column cannot hold empty text, and the writer refuses to write it.
Without `nullable`, a row with no value raises.

**The type each array is opened as** (level 1's `open(dtype, nullable)`,
and the type in its identity, 7.5): its column's `dtype` and `nullable`,
except that a category column with `categories` opens its arrays as
`integer`, and status arrays open as `integer`, not nullable.

**A part** is consecutive rows of every column of its table: `arrays` maps
each column to a level-1 spec, or for the x column a range (7.2); every
column must be given, and all must have the same number of rows, or reading
raises (7.4). `status` (optional) maps a column to a level-1 spec of integer
codes as long as it (section 7.6), and `rowCount` (optional, written by a
scan). Python: `ss.Part(arrays, *, status=None, row_count=None)`. A part whose
columns come from several files is allowed: the arrays name their own files.

### 7.2 The x column

A table
may name one of its columns as its **`x`**: what its rows are ordered along,
such as time, frequency or depth. A table without `x` is just rows: each row
is at its position (7.3).

```json
{"name": "fast", "x": "time", "gapOver": "5 ms",
 "columns": [{"name": "time", "dtype": "datetime"}, {"name": "force", "dtype": "double"}],
 "parts": [{"arrays": {"time": {"kind": "range", "start": "2026-12-18T09:00:00Z", "step": "1 ms"},
                       "force": {...}}}]}
```

In each part, the x column's array is either **stored** (any level-1 array,
read like any other column) or a **range**: evenly spaced values with
nothing stored,

```json
{"kind": "range", "start": "2026-12-18T09:00:00Z", "step": "1 ms", "startRow": 3600}
```

Python: `ss.Range(start, step, *, start_row=0)`. Row n of the part is at
`start + (startRow + n) × step`, exactly (`startRow` is left out when 0).

- **Only the x column** may be a range; a range anywhere else, or in
  `status`, is a `SpecError`. A range has no file and no check: nothing is
  stored or hashed for it, and its start and step are part of the spec's
  identity (7.5).
- **Its row count** comes from the part's other arrays (or its `rowCount`).
  A part whose every array is a range (a table of only an x column) must give
  `rowCount`.
- **`step` is greater than 0.** Each part has its own range, so each part may
  have its own start and its own step (blocks each at their own measured
  rate: `examples/l2/08_own_rate_per_block.py`).
- **What `start` and `step` are** follows the x column's type:

| x column | `start` | `step` |
|---|---|---|
| `datetime` | a moment: ISO 8601 in UTC, ending `Z`, up to nine decimal places of seconds | a duration: `"1 ms"`, `"2500 us"`, `"1/3 s"`; units `ns`, `us`, `ms`, `s`, `min`, `h`, `day` |
| `date` | a day (`"2024-03-30"`), or the column's `unit` period (below) | `"n day"`, or n of the column's `unit` |
| `calendarPeriod` | a period: `"2024-01-15"`, `"2024-W03"`, `"2024-01"`, `"2024-Q1"`, `"2024"` | `"n <kind>"` of the start's kind: `"3 month"`, `"7 day"` |
| `double` | a number, exact: a decimal or a fraction (`"0.1"`, `"1/3"`) | the same |
| `integer`, `natural` | a whole number (`natural`: from 0) | a whole number |

  Numbers are kept as exact fractions, never floats. Durations are whole
  numbers, fractions or decimals with a unit (`"0.001 s"`).

**The axis** follows from the x column's type and unit:

| x column | axis |
|---|---|
| `datetime` | moments: UTC |
| `date`, `calendarPeriod` | calendar periods (dates; with a `timeZone`, UTC) |
| `double`, `integer`, `natural` with a time unit (`ns`, `us`, `ms`, `s`, `min`, `h`, `day`) | elapsed time, in that unit |
| `double`, `integer`, `natural`, any other unit or none | plain numbers (`Hz`, `m`, ...) |
| no x | row position |

- **Calendar columns** are for readings that stand for a whole period:
  daily, weekly, monthly, quarterly or yearly. A `calendarPeriod` column
  holds periods written as above, all of one kind; a `date` column holds
  days, or with a `unit` (`week`, `month`, `quarter`, `year`) the first day
  of each period of that kind, or raises. Weeks start on Monday, as ISO weeks
  do. Its options are the column's:
  - `renderAnchor` (`periodStart`, the default, `periodMidpoint` or
    `periodEnd`) says where in its period a reading is drawn;
  - `timeZone` (an IANA name, such as `"Europe/London"`) says where a day
    begins: with it, a day runs from local midnight to local midnight (23 or
    25 hours on clock-change days). Without it, the column is only dates:
    drawing and comparing by date work, and anything that needs the moment a
    period starts (a UTC axis, data with clock times) raises, asking for a
    time zone, rather than assuming UTC.

  Both are on `date` and `calendarPeriod` columns only (`Column(...,
  time_zone=, render_anchor=)`); elsewhere a `SpecError`.
- **Datetimes stored as numbers**: any file array may
  say `unit` (one of the time units above) and `origin` (a moment), both or
  neither. Its numbers are then `origin + value × unit`, read as `datetime`
  (to the nearest nanosecond); such an array belongs to a `datetime` column,
  else a `SpecError`. Per array, so trials each counting "Time (s)" from 0
  each say their own moment; a column of Unix times is `unit: "s"`,
  `origin: "1970-01-01T00:00:00Z"`. Python: `ss.Csv(path, "t (s)", unit="s",
  origin="2026-12-18T09:00:00Z")`, and the same on `ss.Hdf5`, `ss.Npy`,
  `ss.Raw`. Both are part of the array's identity.
- **Rules for x**: the x column is never `nullable` and
  has no status; NaN, NaT and infinities in it raise `SourceChangedError`.
  Its type is `datetime`, `date`, `calendarPeriod`, `double`, `integer` or
  `natural`; anything else is a `SpecError`.
- **x never decreases**, within a part or from one part to the next; parts
  are listed in order of x. Equal stored values are allowed (two readings at
  one moment). A range is checked exactly when the spec is made: a range
  part after a range part must begin strictly after it ends, once both counts
  are known (else when read). Stored values are checked when read: within
  each block, at each block's start against the block before (read for it if
  need be), and at each part's start against the part before, skipping empty
  parts; any decrease raises `SourceChangedError`. Where an increment begins,
  `after()` checks its first row against the last row of `previous`
  (section 10). Data whose x goes back and forth (a hysteresis loop) has no
  x: a plot picks the column it draws along, as it would any column.
- **`gapOver`** (optional, on the table, in the x column's units): a longer
  step between neighbouring rows is drawn as a gap, not a line. A duration
  for `datetime` (`"5 s"`); a plain number in the column's unit for numbers
  (`"1.5"`); `"n day"` or `"n week"` between periods' first days for a
  calendar. It also decides joins (7.3).

**Values as well as text**. Where a range
takes text, `ss.Range` also takes a value that says the same thing exactly,
and writes it as the text the spec holds, so the JSON form is unchanged:

- a moment: a timezone-aware `datetime`, or a `numpy.datetime64` (taken as
  UTC), written in UTC ending `Z`, to the nanosecond, without trailing
  zeros. A naive `datetime` raises `SpecError` (give it a tz), as do NaT and
  a time finer than a nanosecond;
- a duration: a `timedelta` or `numpy.timedelta64`, written as a whole
  number of the largest unit that holds it exactly (`"90 s"`, `"2 min"`,
  `"250 us"`), else as a fraction of a second (`"1/1000000000000 s"`). Month
  and year `timedelta64`s are refused;
- a period: a `date` (or a day `datetime64`), written as the period of the
  step's kind it is the first day of, else `SpecError`;
- a number: an int as it is; a float as the shortest decimal that reads back
  as it (`float(text) == value`; a float32 0.1 is `"0.1"`), with no
  exponent; NaN and infinity raise. A `Fraction` or `Decimal` is written
  exactly: a decimal if it has a finite one, else `"p/q"`.

Whether the text suits the column (a moment for `datetime`, a duration step)
is checked when the `Table` is made.

### 7.3 Parts and x

A part's x is its own: a range gives every row's place exactly, from the
part's own `start`, `step` and `startRow`, and a stored x gives it in the
file. Nothing depends on another part, so dropping or slicing parts never
moves a row, and every place is exact, whatever the step: a part that
begins at row 100,000 of a 44.1 kHz recording says `"startRow": 100000`,
not a rounded moment.

```text
"parts": [{"arrays": {"time": {"kind": "range", "start": "2026-12-18T09:00:00Z", "step": "1 ms"}, ...}},
          {"arrays": {"time": {"kind": "range", "start": "2026-12-18T09:00:00Z", "step": "1 ms",
                               "startRow": 3600000}, ...}},                          // straight after
          {"arrays": {"time": {"kind": "range", "start": "2026-12-18T10:06:40Z", "step": "1 ms"}, ...}}]
                                                                                    // after a pause
```

- Scans, `after()` and the writer's rollover set each part's range: a
  template's range goes on from the rows before it (`startRow`), and a file
  that holds its own range keeps it (section 8, 12.5).
- **Rules**: `startRow` ≥ 0;
  parts are listed in order of x and may not overlap (7.2). A part may have
  no rows, and gives no `PartReader`; a table may have no parts.
- **Row 0 of a part is the first row of its arrays' extents**, never a row
  number taken from a file: so a CSV check that starts after its file's first
  block, whose row numbering is trusted, never moves a place.

Rows also have a **position**: their number counting through the table's
parts, from the table's `firstPosition` (default 0). Positions say only how
far a read has got (`after`, section 10), never where a row is on x, except
in a table with no x, which is drawn by position. A scan that drops rows
(`drop: "oldest"`) raises `firstPosition` by as many rows, so the remaining
rows keep their positions.

**Joins**.
`PartReader.joins_previous` says whether a part continues the one before it.
A table's first part: false. Then:

- **without `gapOver`**: a part whose x is a range joins only if the part
  before is a range with the same step and this one continues it exactly
  (its first value is the previous part's last plus the step); a part whose x
  is stored always joins; in a table with no x, every part joins;
- **with `gapOver`**: a part joins when its first x minus the last x before
  it is at most `gapOver`, whether either is a range or stored.

Every library draws a break where it is false, and with `gapOver` also
between neighbouring rows further apart than it, part boundaries included.

### 7.4 Reading one

```python
with spec.open() as recording:            # opens no file yet
    force = recording.column("force")     # one column, through every part of its table
    force.read()                          # every row
    force.read(70_000, 70_010)            # rows by table position, across parts
    force.status                          # its status codes read the same way, or None
    force.positions                       # (first, end): from the table's firstPosition

    table = recording.table_of("force")   # part by part

    for part in table.parts():            # a PartReader for each part with rows
        part.positions                    # (first, end)
        part.x                            # the x column's ArraySource (a RangeSource for a range), or None
        part.arrays["force"]              # an ArraySource of the column's type, opened when first used
        part.status.get("force")          # an ArraySource of codes, or None
```

**What is checked when**:

- **When the spec is made** (`SpecError`), all that needs no file: every
  column has an array in every part, status codes are unique, have labels
  and at most 30 mean `absent`, status is given only with status codes, the
  x column and its type, each range against its column, and the order of
  ranges (7.2), `sameAs` (6.1), and a binary `rows` extent that disagrees
  with `rowCount`.
- **A part's row count** is its `rowCount`; else the length of a binary
  `rows` extent; else the length of its first column's array, opened when
  the count is first needed (for positions, or for the overlap check).
  `checked()` and scans always write `rowCount`, so positions need no file.
- **When an array is first used** (`part.arrays[name]`, and the same for
  status), it is opened (`SourceChangedError`): its file, its type (7.1,
  "Column types"), and that it has the part's row count. Overlapping
  range parts are found once their counts are known: a `SpecError` if the
  counts were given, else `SourceChangedError`.
- **As values are read**: cells that do not parse, values that break their
  type's rules, undeclared status codes, a decreasing x.

`recording` closes every reader it opened when closed. It keeps at most
64 readers open at once (`seriessource.reading.MAX_OPEN_READERS`), closing
the least recently used, so a folder of a few hundred files stays within
the system's limit on open files; one closed so is opened again when next
read, and must find its file with the identity it first had, or
`SourceChangedError`.

**A `ColumnReader`** (`recording.column(name)`) reads one column through
every part of its table, by table position: `positions`, `length`, `dtype`
(the column's type as it opens), `read(start=None, stop=None)` (the whole
column by default; outside `positions`, `IndexError`) and `status`, a
`ColumnReader` of its codes, or None when no part gives them. Reading the
status of a part that gives none, while others do, is a `SpecError`.

**A `PartReader`** is a part opened for reading: its `table` (the `ss.Table`), the
part's rows' `positions`, `row_count`, `joins_previous` (7.3), and readers
of its `arrays` and `status`. It holds open files, so the recording that
gave it closes it.

**`part.x`** is the reader of the table's x column in
this part, `part.arrays[table.x]`, or None for a table with no x. A stored x
is an ordinary `ArraySource`. A range is a **`RangeSource`**, which reads as
any other (`read(start, stop)`, `iter_blocks`, `dtype`, `length`,
`identity()`; outside the part's rows, `IndexError`) and says exactly where
the part's rows are: `start`, the exact place of the part's row 0 (its
`startRow` folded in), and `step`: `Fraction`s of a second since
1970-01-01T00:00:00Z for `datetime`, `Fraction`s in the column's unit for
numbers, or for a calendar the first `ss.Period` (its `kind` and `ordinal`; `str()` its text) and a whole number of
periods. Floats are made from these by the libraries, never stored.

| x column | a range reads as |
|---|---|
| `datetime` | `datetime64[ns]`, exact when a whole number of nanoseconds, else the nearest, half up; outside 1678 to 2262 raises `ss.Error` |
| `double` | float64, the float nearest the exact `start + n × step`, rounded once |
| `integer`, `natural` | int64, exact (`ss.Error` past ±2^62) |
| `date` | `datetime64[D]`, each period's first day |
| `calendarPeriod` | period text (`"2024-01"`, `"2025-W01"`, `"2024-Q2"`), an object array |

**Several columns of one CSV in one pass** (requirement 4): the CSV arrays
of a part that share a file, format, `bytes` and check share one reader,
which reads, verifies and splits each block once and keeps its cells. Each
column converts only its own cells, when it is read, so a bad cell in a
column not read never raises. Status columns from the same file join it.
Its split blocks are kept within one 32 MB (section 6.2), and each column
keeps its own converted values within its own 32 MB, as any reader does
(the share is one pass, not one budget). Columns
read in step (a range of rows of each, then the next range) split each
block once; reading one column whole, then the next, splits again any block
the 32 MB could not keep.

### 7.5 Identity

Two digests over RFC 8785 canonical JSON:

- **`dataSha256`**: everything values depend on, in a normalised form
  (defaults filled in, durations and moments as exact seconds (below), a
  range as the exact place of the part's first row, so 09:00:01 with
  `startRow` 0 and 09:00:00 with `startRow` 1000 at 1 ms are the same): each
  table's x and `gapOver`, column
  names, dtypes and `nullable`, category codes and their labels (the label is
  the value seen), status codes and their meanings, and for each
  array its kind, what it selects (dataset, column, field, CSV column and
  format), its rows within the file's data, and its content:
  - with block checks (whether a `path` or a `url`): the `dtype`, and the
    `rows` and `sha256` of the blocks it overlaps; for a CSV, its `header`,
    `firstStart` and each block's `end` too, and the column's type as read;
  - a `url` without them: the file's `sha256`;
  - unchecked: its resolved path, size, modification time, change time and
    inode, so it has an identity only on this computer and only until the file
    is touched. An open reader's identity is of the file as it was opened, and
    raises if the file has since changed.

  Never paths of checked files, URLs, a raw file's byte `offset`, `id`, `title`, column
  labels, units, descriptions, provenance, status labels, markers, colours or
  signatures: copying, moving or renaming a file, or
  correcting a unit, does not make a cache stale. The same data checked
  another way, or converted, is a new source.
  The exact object, hashed as canonical
  JSON:

  ```text
  {"statusCodes": [{"code", "meaning"}, ...]            sorted by code
   "tables": [{"name",
               "x": <the x column's name>,               left out with no x
               "gapOver": {"seconds" | "days" | "value": "<p/q>"},   left out without
               "columns": [{"name", "dtype", "nullable",
                            "categories": [{"code", "label"}, ...] sorted by code,
                            "unit": <a date column's period kind>,
                            "renderAnchor", "timeZone"}],        calendar columns
               "parts": [{"arrays": {column: <array identity, hex>},
                          "status": {column: <array identity, hex>}}]}]}
  ```

  One exact form throughout: a number is
  a reduced fraction written `"p/q"`, `"/q"` left out when q is 1, a minus
  sign in front if negative (`"1/3"`, `"5"`, `"-1/2"`). A range's identity
  is the digest of what its rows hold:

  ```text
  {"kind": "range",
   "first": {"moment": "<seconds since 1970-01-01T00:00:00Z>"} | {"value": "<p/q>"} | {"period": "2024-01"},
   "step": {"seconds": "<p/q>"} | "<p/q>" | "3 month",
   "rows": <the part's row count>,
   "readAs": {"dtype": <the column's type>}}
  ```

  with `first` the exact place of the part's row 0, so `firstPosition`, the
  row counts of earlier parts and how a range was written stay out of it.
  A calendar column's `renderAnchor` (default `periodStart`) and `timeZone`
  are in its column's identity, and a `date` column's period kind (`unit`,
  default `day`); a number column's unit is a label and is left out.
  `gapOver` is exact: `{"seconds"}` for `datetime`, `{"days"}` for a
  calendar, `{"value"}` for numbers. `rowCount`, `firstPosition`, and how a
  place was written are left out. `nullable` is
  false for `double` columns (7.1). An array's
  identity is `ArraySpec.identity(dtype, nullable)` with its column's type,
  so the same file read as two types has two identities (7.4, lightspeed's
  caches); a `url` without block checks is its `sha256` and its extent,
  never downloaded for it; an unchecked file is its selection and its
  stat, never opened for it.
- **`contentSha256`** (`spec.content_sha256()`): the canonical JSON of the spec as saved with
  every array's `file` removed (checks, extents and selections kept): its
  data, and everything said about it (id, title, provenance, labels, units,
  status codes), but not where its files are. So moving it, bundling it, or a
  `url` becoming a `path` keeps it.

**Files, and moving them**.
`spec.files()` gives the local files a spec reads, as absolute path text,
once each, in order (`spec.urls()` gives its `url` files). The file a spec
is stored in counts once the spec is loaded, its `SELF` resolved; a `SELF`
not yet given its file raises `SpecError`. `spec.relocated({old: new})` is
the same spec reading moved files, with its checks, extents and identities
unchanged; a path the spec does not read raises `SpecError`.
`table.array_identity(part, kind, name)` is one array's identity at the
type it opens as (`kind` `"arrays"`, at its column's type, or `"status"`,
as `integer`; `part` a part number): what `dataSha256` and lightspeed's
pyramid keys hold.

**Signatures** (limelight's Ed25519 `DocumentSignature`) sign SHA-256 of
`"seriessource-signature-v1\0"` followed by `contentSha256`: a signed
recording's units, labels and provenance are covered as well as its data,
and the prefix keeps a signature from being replayed as one of another
kind. seriessource carries signatures and gives the digest to sign
(`spec.signing_digest()`); limelight verifies them, so seriessource needs no
cryptography library. A spec can be signed only if every array, `url`s
included, has block checks, so a signature covers the data without the
signer re-reading it, a reader verifies it without downloading anything, and
`LL bundle` keeps it. `spec.verify(progress=)` reads and checks every block,
for anyone who wants an edited file found before it is read.
limelight v1 signatures, which sign a file's SHA-256, do not carry over.

### 7.6 Status: valid, skipped and absent rows

A column may carry a status code per row, saying whether that row is good.
The recording lists its codes once in `statusCodes`, each with a `meaning`:

- `valid`: a good row;
- `skip`: ignore the row, without marking it missing;
- `absent`: missing. Each `absent` code may have its own `label`, `marker`
  and `color` ("sensor dropout", "saturated"); at most 30. `marker` is one of
  `cross`, `circle`, `square`, `triangle`, `diamond`, `none`; `color` is
  `#rrggbb`, `#rrggbbaa` or a CSS colour name (`ss.is_color(text)` says
  whether a text is one); either on a `valid` or `skip`
  code is a `SpecError`, so a file valid here draws in every library.

A part's `status` maps a column to an integer array of codes as long as it,
read and checked like any other array (opened as `integer`, not nullable,
7.1); its keys are data columns of that table, never the x column. A NaN in a `valid` row of a `double`
column is missing too. A code not in `statusCodes` raises when read.

**Without codes given**, helpers and the writer use the pair
`ss.VALID_ABSENT`: `0` valid, `1` absent.

### 7.7 Making specs: helpers

One function per kind of file, each giving an ordinary `RecordingSpec`
(named `from_…` so they are not mistaken for the level-1 `ss.Hdf5`,
`ss.Npy`, `ss.Raw`):

```python
spec = ss.load("trial-07.ssrec")      # a saved spec; ss.load_template("rig.sstemplate") a template
spec = ss.load("run.h5")              # a file holding its own spec (RecordingWriter output)

spec = ss.from_hdf5("big.h5", "/y", step="1 ms")
spec = ss.from_hdf5("run.h5", ["/x", "/force"], step="1 ms", start="2026-12-18T09:00:00Z",
                    status={"force": "/force_status"})
spec = ss.from_hdf5("m.h5", {"force": ("/m", 2)}, table="rig",          # column 2 of a 2-D dataset
                    columns=[ss.Column("force", "double", unit="N", label="Force", nullable=True)])
spec = ss.from_npy("y.npy", step="1 ms")
spec = ss.from_raw("dump.bin", dtype="<f4", step="20 us")
spec = ss.from_csv("trial-07.csv", x="Time (s)", columns=[ss.Column("Time (s)", "double", unit="s")])
spec = ss.from_csv("trial-07.csv", {"time": "Time (s)", "force": "Force (N)", "state": "State"}, x="time",
                   columns=[ss.Column("time", "double", unit="s"), ss.Column("state", "category")],
                   status={"force": "Force OK"})
spec = ss.from_csv("trial-07.csv", x="Time (s)", columns=[ss.Column("Time (s)", "double", unit="s")],
                   origin="2026-12-18T09:00:00Z")
spec = ss.from_csv("daily.csv", step="1 day", start="2024-03-30", time_zone="Europe/London")
```

- **Evenly spaced x is said one way everywhere: `step=` and `start=`**, in
  every helper and in the writer's `out.table` and `out.part` (12.1). The
  one rule, `ss.helpers.x_range`, makes the x column and its range:
  - a duration step and a moment start: a `datetime` column;
  - a duration step and an elapsed start (`"0 s"`, the default; `"0 us"`):
    a `double` column in the start's unit, its range in that unit
    (`step="1 ms"` from `"0 s"` is `Range("0", "0.001")`);
  - a calendar step (`"1 day"`, `"1 month"`), which needs a start (its first
    period): a `date` column for days, else a `calendarPeriod` column;
    `time_zone=` is its `timeZone`.

  The column is named `x=` if given, else after the period of a calendar
  step (`day`, `month`, `week`...), else `time`: the same name in the
  helpers and the writer. A column the writer is given with that name is the
  x column instead, and the range is read as it (a number column in a time
  unit takes durations, `start` default 0). A bare number step with no
  declared column is refused, since it has no unit. A file column with the
  added x column's name raises, saying to rename it.
- **x stored:** `x=` names a column of the file as the table's x (with
  `origin=` too, its numbers in its time unit, counted from that moment, are
  a `datetime` column, 7.2). `x=` naming a file column and `step=` together
  raise.
- **Columns are described one way: `columns=`**, a list of `ss.Column`
  for the columns it names (their type, unit, label, description, nullable,
  categories). The others keep the type the file gives them (`double` for
  CSV). A name that is no column raises.
- **Column names** come from the data: a dataset's last name (`/force` is
  `force`) or the CSV header; or the keys of a map, `{"force": "/a/x"}` for
  HDF5 (a value `("/m", 2)` is column 2 of a 2-D dataset), `{"force":
  "Force (N)"}` for a CSV's headers (from_csv's second argument, which may
  also be a list of headers: those columns only). `status=` and `columns=`
  use these names.
- **Defaults:** `id` is the file's name without its extension; the one table
  is named `"t"`, or `table=`; an `x=` column stays a column of the table;
  status columns are not data columns.
- **CSV** reads its columns in one pass, as `double` unless `columns=` says
  otherwise. Types are never guessed: a cell that does not parse raises,
  naming the line.
- **Categories:** `ss.Column("state", "category", categories={0: "idle", 3:
  "running"})` labels an integer column's codes; without `categories`, each
  category is named by its number, or text is read as strings.
- **Status:** `status=` maps a column to the dataset or CSV column of its codes,
  and `codes=` lists what they mean (default `ss.VALID_ABSENT`). A spec
  without `status=` has no `statusCodes`.
- **Types from HDF5** (`ss.from_hdf5`): float32 and float64 are `double`,
  signed integers `integer`, unsigned `natural`, booleans `boolean`, strings
  `text`; an enum or any other type (float16) raises (7.1). `columns=`
  overrides. Two datasets with one last name raise, asking for a map; a 2-D
  dataset without a column raises, asking for `("/m", 0)`.
- **`ss.from_csv`** reads only the header: cells are parsed when read.
- **`spec.renamed({...})`** renames columns everywhere: the table's `x`,
  status keys, `sameAs`. An unknown name or two columns with one name raise.
- Helpers describe files as they are and write nothing; `spec.checked()`
  freezes a spec with block checks, hashing each CSV file once and writing
  `rowCount` and `sameAs`; `spec.save(path, *, overwrite=False)` writes its
  JSON in one step (a temporary file, then a rename).
- **Nothing is replaced unless asked.** `spec.save`, `template.save`,
  `ss.RecordingWriter` and `ss.bundle` (and pfig's `write`) take
  `overwrite=False`: a file already where they write is a `FileExistsError`,
  raised before anything is written, unless `overwrite=True`. Replacing a
  data file silently would invalidate every spec checked against it.

### 7.8 Images

A recording gains **`images`** beside `tables`: each is one
`Array2D` with what its values and axes mean. A recording has at least one
table or image; `tables` may be empty.

```json
{"seriessource": 1, "kind": "recording", "id": "sound",
 "tables": [...],
 "images": [
   {"name": "spectrogram", "dtype": "double", "unit": "dB", "label": "Power",
    "values": {"kind": "hdf5", "file": {"kind": "path", "path": "sound.h5"}, "dataset": "/power",
               "shape": [1025, 2928], "check": {...}},
    "rowAxis": {"name": "frequency", "unit": "Hz", "label": "Frequency",
                "edges": {"kind": "hdf5", "file": {"kind": "path", "path": "sound.h5"},
                          "dataset": "/frequency_edges", "check": {...}}},
    "columnAxis": {"name": "time", "dtype": "datetime",
                   "centres": {"kind": "range", "start": "2026-12-18T09:00:00.02048Z", "step": "20.48 ms"}}}]}
```

A minute of sound at 50,000 Hz, in windows of 2,048 samples every 1,024
(20.48 ms), each at its window's centre, 1,025 frequency bins between
stored edges. Python:

```python
ss.Image("spectrogram", ss.Array2D.hdf5("sound.h5", "/power"), unit="dB", label="Power",
         row_axis=ss.ImageAxis("frequency", unit="Hz", edges=ss.Hdf5("sound.h5", "/frequency_edges")),
         column_axis=ss.ImageAxis("time", centres=ss.Range("2026-12-18T09:00:00.02048Z", "20.48 ms")))
```

**An image**: `name`, `values` (an `Array2D`), `dtype` (default `double`),
and optional `unit`, `label`, `description`, `categories`, `rowAxis`,
`columnAxis`.

- **Names**: an image's name follows the column-name rule and is unique
  among the recording's column, table and image names, so limelight's
  `id['name']` names a column or an image, never both.
- **Types**: `double` (float64; NaN is a missing value), `integer`,
  `natural`, `boolean`, and `category` with `categories` (codes, as 7.1:
  a code not listed raises when read). Other types, `nullable`, and
  `category` without `categories` are a `SpecError`. No status (7.6).
- **No parts, joins, templates or following**: an image is one array in one
  file. Templates (section 8) make tables only; `after()` (section 10)
  keeps images that are unchanged and raises for one that is not, since an
  image never grows.

**An axis** (`rowAxis`: down the array's rows, its first index;
`columnAxis`: along each row, its second) has optional `name`, `unit`,
`label`, `description`, `dtype` (`double`, the default, or `datetime`), and
at most one of:

| Field | Holds | Rules |
|---|---|---|
| none | positions 0 to n − 1 | `dtype` `double` |
| `centres`: a range | `{"kind": "range", "start", "step"}`, exact, as 7.2's; cell i's centre is `start + i × step` | a number range may **step down** (an image's rows from the top); a `datetime` range steps up; `step` ≠ 0; no `startRow` |
| `centres`: an array | a level-1 1-D array (`ss.Hdf5`, `ss.Npy`, `ss.Raw`) of n values | strictly increasing or strictly decreasing, finite |
| `edges`: an array | n + 1 values: where each cell begins and ends (uneven bins) | the same |

- **n** is the image's rows for `rowAxis` and its columns for `columnAxis`.
  A stored array of another length raises when opened
  (`SourceChangedError`; a `SpecError` when its `rows` already show it).
  A range is never `edges`: a range of edges is the range of centres half
  a step in, so there is one way to say it.
- **Coordinates are numbers or moments.** A `double` axis's values are
  float64 (stored as `f4` or `f8`), with a unit that is a label, and a time
  unit (`ns`... `day`) makes it elapsed time, as for an x column (7.2's
  table of axes). A `datetime` axis's values are moments: a range's start
  a moment ending `Z` and its step a duration, or a stored array of int64
  nanoseconds since 1970 (7.1); so a spectrogram's time lines up with a
  table's `datetime` x on one UTC axis. A range whose start disagrees with
  the axis's `dtype` is a `SpecError`. Dates, calendar periods and text
  coordinates are refused (`SpecError`), as is a `datetime` axis whose
  coordinates step down.
- **Identity** (7.5): `dataSha256` gains each image's name, `dtype`,
  category codes and labels, its array's identity, and each axis's `dtype`
  and coordinates (a range's exact start and step; an array's identity),
  noting `centres` or `edges`. Names of axes, units, labels and descriptions
  stay out, as for columns.

**Reading** an image:

```python
with spec.open() as recording:
    image = recording.images["spectrogram"]        # an ImageReader, opening its files when first read
    image.shape                                    # (1025, 2928)
    image.read()                                   # float64, as the image's dtype says (7.1)
    image.read(rows=slice(0, 100), columns=slice(1000, 2000))
    image.row_axis.edges()                         # float64, 1,026 edges
    image.row_axis.centres()                       # float64, 1,025 midpoints of the edges
    image.column_axis.centres()                    # datetime64[ns], 2,928 window centres
    image.column_axis.range                        # exact start and step (Fractions, as a RangeSource), or None
    spec.images["spectrogram"].column_axis         # the ss.ImageAxis, with its unit and label
```

- **`centres()`** and **`edges()`** always give both: stored centres as
  they are, their edges the midpoints between them, the ends half a
  neighbour's step out; stored edges as they are, their centres the
  midpoints; a range's exact values, rounded once (7.4); positions 0 to
  n − 1 and edges −0.5 to n − 0.5. An axis of one cell with stored centres
  has no edges (`ValueError`, saying to store edges).


## 8. Level 3: `RecordingSpecTemplate`

A template is a `RecordingSpec` whose parts are made by a rule: a glob of
files, and in each table one part written with file patterns. `scan()`
fills the part in for every matched file and gives an ordinary, checked
`RecordingSpec`.

```json
{"seriessource": 1,
 "kind": "template",
 "files": {"kind": "glob", "glob": "run-*.csv"},
 "updates": "append",
 "id": "rig",
 "statusCodes": [...],
 "tables": [{"name": "t",
             "x": "time",
             "columns": [{"name": "time", "dtype": "double", "unit": "s"}, ...],
             "part": {"arrays": {"time": {"kind": "range", "start": "0", "step": "0.001"},
                                 "x": {"kind": "csv", "file": {"kind": "pattern", "pattern": "{file}"},
                                       "column": "Position (mm)"}}}}]}
```

```python
template = ss.RecordingSpecTemplate(
    files=ss.Glob("run-*.csv"), updates="append", id="rig",
    tables=[ss.TableTemplate("t", x="time",
                             columns=[ss.Column("time", "double", unit="s"), ss.Column("x", "double")],
                             part=ss.Part(arrays={"time": ss.Range(0, "0.001"),
                                                  "x": ss.Csv(ss.FILE, "Position (mm)")}))])
```

`ss.RecordingSpecTemplate(id, *, files, tables, updates="none", drop=None,
title=, provenance=, status_codes=)`; `ss.TableTemplate(name, *, columns,
part, x=, gap_over=)`; `ss.Glob(pattern)`; `ss.FilePattern(text)`, and `ss.FILE`,
which is `ss.FilePattern("{file}")`.

- **`files`: a glob**. Only `*`, `?` and
  `**` are special; everything else, `[` included, is literal, with no
  escapes. `*` and `?` never match `/`; `**` is a whole path segment matching
  zero or more folders, without following links to folders. A wildcard never
  matches a name starting with `.` (temporary files, section 12.1); a
  literal segment may. Only files match (or links to files), by case. One
  file matched twice (through a link, or a hard link) is a `SpecError`, since
  its rows would be read twice. In
  Python a relative glob is made absolute from the current folder; in JSON
  it is relative to the document's folder. **Order:** each path, relative
  to the glob's fixed leading folders, compared segment by segment, each
  segment split into runs of ASCII digits and of other characters; a digit
  run compares by its value and before text, text by code point; a full tie
  by the paths themselves. So `run-9.csv` comes before `run-10.csv`. **A glob
  that matches no file** raises `SourceMissingError`, so a typo cannot pass
  as an empty recording.
- **`part`: one level-2 part, with file patterns**. Every array's `file` is a pattern (`{"kind": "pattern",
  "pattern": ...}`): `{file}` is the matched file's absolute path, `{dir}`
  its folder, `{stem}` its name without its last extension. A pattern
  begins with `{file}` or `{dir}/`, and holds no other braces. So
  `ss.FilePattern("{dir}/{stem}.status.csv")` pairs each log with a file
  beside it. At least one array's pattern is `{file}`: that is how a part is
  matched to its file. The template's part has no `check`, `rows`, `bytes`,
  `rowCount`, or range `startRow`: `scan` gives them. Its x may be a range,
  the first file's: each file's part takes it on from the rows of the files
  before it (`startRow`), as one recording split into files. A pattern anywhere
  but a template, or a level-1 `open()` of one, is a `SpecError`.
- **`updates`**: section 11.2. `"none"` (the default, left out of the JSON),
  `"append"` or `"replace"`; one field, read as it is (no `mode`).
- **`drop: "oldest"`** (optional) lets a logger delete its oldest files
  (section 11.2). Only with `updates: "append"`, and not where a table's
  template part has a range x: each file's range goes
  on from the rows before it (`startRow`), so a scan after a deletion would
  move every row; such a template raises `SpecError`, saying to store x in
  the files. A stored x, or no x, is allowed (a table with no x is drawn by
  position, which `firstPosition` keeps). A `partsFromFiles` template may
  drop whatever its x, since each file keeps its own range.
- **Files that hold their own spec** (`"partsFromFiles": true`,
  `parts_from_files=True`, for a writer's rolled files): the template's tables
  have no `part`; each matched file's spec gives its parts (section 12.5).
  `templateSha256` holds `"partsFromFiles": true` when set.
- **`templateSha256`** (`template.template_sha256()`), exactly: the canonical JSON of `{"files": <the glob, absolute>,
  "updates", "drop", "statusCodes": [{"code", "meaning"}] sorted by code,
  "tables": [{"name", "x", "gapOver", "columns": [<as in dataSha256>],
  "part": <its JSON, CSV formats resolved, a range as written>}] sorted by
  name}`. Never `id`, titles, provenance, column
  labels, units, descriptions, or status labels, markers and colours: a
  follower's state survives correcting them. Moving the files, or changing
  what they may do, starts a follower again.

Every spec a template makes has block checks and extents and a `rowCount`
on every part, and each range part its own `startRow` (left out when 0).

## 9. Scanning

```python
spec = template.scan()                    # from scratch
spec = template.scan(since=previous)      # incremental: previous, plus what is new
```

`scan` is a pure function of the template, the files and `previous`. It
writes nothing. Each matched file gives one part in every table, in order.

**The open part** is the last matched
file's part under `updates: "append"`: the one file still being written.
Only the open part:

- **waits** for a CSV header not yet complete (every line before the first
  record, each with its line end), and for a paired file not there yet: the
  file is left out, for the next scan. Anywhere else these raise;
- **leaves out a last record without its line end**, for the next scan.
  Once a newer file exists the logger has moved on, and it is a row;
- **has the least row count of its arrays** (status and paired files
  included), and every extent is cut to that count: a raw file caught in the
  middle of a record has one more `x` than `y`. Anywhere else, arrays of
  different lengths raise;
- **may grow**, in its CSV and raw files: an HDF5 or `.npy` file that grew
  raises. An HDF5 or `.npy` file is written whole, with exactly its part's
  rows, so it is never cut: one with more rows than the part's growing files
  raises.

A file whose last record was read without its line end was read as
finished: it may not change again, and a file read before may never hold
fewer rows. A
headerless UTF-8 file that is the open part waits while it holds fewer
bytes than a BOM, since it may yet begin with one.

**`scan(since=previous)`**, by `updates`:

- `"append"`: every file of `previous` still exists (or was dropped,
  section 11.2), in the same order, and no new file sorts before the last of
  them. The files before `previous`'s last part are as they were: their CSV
  and raw files end where their extents end. `previous`'s last part may have
  grown: its last, short block is re-read and must hash as before, its
  header too, and its checks are extended from there to the new end (to the
  file's end, last record included, if a newer file now exists). New files
  give new parts. So a scan reads one block and the new bytes, and a log
  followed every second is one part, not 86,400 a day. A change further
  back is caught when that block is next read (section 6.2). **A follower
  never reads it again**, so a rewrite of rows it has read (in an HDF5 or
  `.npy` file, or a full block) goes unnoticed by it: checking would mean
  reading every file at every scan. Readers of the whole spec catch it
 .
- `"none"`: the same files, each CSV and raw file ending where its extent
  ends; `previous` is returned as it is. A file that appeared or grew raises
  `SourceChangedError`, one that went `SourceMissingError`.
- `"replace"`: the same as `scan()`, once `previous` is checked to be this
  template's.

Blocks are fixed (section 6.1) and extents and ranges explicit (section 7.3),
so scanning incrementally, in any number of steps, gives the same spec as
one scan from scratch, block for block, without `drop`. Tests check this
with a logger in another process.

`previous` must be this template's: its parts are the template's part
filled in for its files, or `scan` raises `SpecError`.

## 10. Comparing specs: `after`

```python
new = spec.after(previous)   # a RecordingSpec of the rows of spec past previous, by position
```

- **By position**, table by table.
  `previous`'s parts whose rows all lie before `spec`'s `firstPosition` were
  dropped (`drop: "oldest"`); a part `spec`'s `firstPosition` falls inside
  raises `SourceRewrittenError`. Every part of `previous` dropped, its last
  too, raises `RowsLostError`: rows written to it after it was read may have
  gone, and the order of x cannot be checked across it. The rest of `previous` must be a prefix of
  `spec`: its parts equal `spec`'s first parts, its last perhaps a prefix of
  `spec`'s (the same files, format and selection, an extent that ends no
  later), and every full block both hold must have the same hash, which is
  compared without reading. `previous`'s last, short block may have grown,
  so `after` re-reads it, verified against `previous`'s check (one block);
  otherwise it raises `SourceRewrittenError`. The result's `firstPosition`
  is where `previous` ends.
- **What it needs**: every array of both
  specs has block checks and an extent, or `SpecError`. Tables match by
  name, columns (as in `dataSha256`: names, types, `nullable`, categories;
  never labels or units), `x` and `gapOver`; parts are compared
  with paths resolved and CSV formats resolved, ignoring the last part's
  `rowCount`.
- **The order of x** where the increment begins: a stored x's first new
  row is checked against `previous`'s last row (7.2), reading at most one
  more block; a decrease raises `SourceChangedError`.
- The result's last part, cut, has its extents moved on and its range's
  `startRow` raised by the rows before (its `start` and `step` kept), and its
  tables a `firstPosition`, so read on its own it gives the same x and
  positions as within `spec`.

## 11. Following

### 11.1 A follower

A follower turns new rows into its own output. **Its state belongs to that
output**: it records how far the output has got, so it
lives where the script says, normally beside the output, and is deleted with
it.

```python
with template.follow(state="results/peaks.ssfollow") as new:   # a path, required
    if new.from_scratch:
        peaks.clear()
    with new.spec.open() as recording:
        for part in recording.table_of("force").parts():
            peaks.extend(find_peaks(part.arrays["force"], first=part.positions[0]))
    peaks.save("results/peaks.csv")
# the state is saved here, only if the block did not raise
```

`template.follow(state, from_scratch=False)` takes the lock `state +
".lock"` (waiting for it, with no time limit), loads the state, scans, and
gives `new`:

- `new.spec`: the rows to read: `scanned.after(saved)`, or all of `scanned`
  when starting from scratch;
- `new.scanned`: the whole scanned spec, which is saved;
- `new.from_scratch` and `new.reason`: `"asked"` (`from_scratch=True`),
  else `"first"` (no state file), else `"replaced"` (`updates: "replace"`
  and the scanned spec differs from the saved one in its files, extents,
  checks, times or anything else `templateSha256` would hold, growth
  included; a corrected label, unit or title does not count), else `None`.

When the block ends without raising, the state is saved, to a temporary
name and renamed. If it raises, nothing is saved, and the same rows come
next time.

- **No shared folder, no names.** Two scripts, or two outputs of one script,
  give two paths, so they cannot share a position by accident.
- **To start again, delete the output and its state together**, or use
  `from_scratch=True`.
- **The same script, run twice at once**, uses the same path: the second waits
  for the lock.
- **Lost updates are checked, not only locked against.** The state's
  `version` is 1 when first saved (a missing file counts as 0); just before
  saving, the file is read again, and a version other than the one loaded
  raises `FollowerConflictError`. This catches a second process where locks
  do not hold (network file systems), and a script that saved state by hand.
  Locks are filelock's (`flock` / `msvcrt.locking`), let go when the process
  ends.
- **The state file** is `{"seriessource": 1, "kind": "followerState",
  "template": <templateSha256>, "version": n, "spec": <the scanned spec,
  paths absolute>}`: absolute, since the state lives beside the output, not
  the data. A state saved for another template raises, rather than being
  read as a position in these files. `ss.load(state)` gives its spec
 .
- A crash after the output is saved but before the state is gives the same
  rows again; each `PartReader` carries its positions, so output that
  records its last position skips them.

**Without a state file:** a caller that holds its own spec reads
incrementally with `template.scan(since=my_spec)` and `.after(my_spec)`,
writing nothing (requirement 1).

### 11.2 What files may do: `updates=`

| `updates` | Files may | A scan with `since` |
|---|---|---|
| `"none"` (default) | not change | checks sizes; raises if anything grew, appeared or went (section 9) |
| `"append"` | new files may appear after the last one; the last file's CSV and raw files may grow at the end | extends the last part and adds new ones: **incremental** |
| `"replace"` | change in any way | scans again; a follower starts from scratch when anything changed: **from scratch** |

Under `"append"`, these raise `SourceRewrittenError`, naming the file: a file
shorter than `previous` covers, or whose last block changed; a file before
the last that grew; a new file that sorts before one already read.

**Files gone**, checked in this order:

1. `previous`'s last file is gone: `RowsLostError`, since rows the follower
   had not read yet may have gone with it.
2. Without `drop`, any file of `previous` gone: `SourceRewrittenError`.
3. With `drop: "oldest"`, a file gone while an earlier one remains:
   `SourceRewrittenError`. Otherwise the gone files are the oldest: their
   parts are dropped, and the table's `firstPosition` rises by their
   `rowCount`s, so every remaining row keeps its position (section 7.3).

## 12. Writing

The same specification is the output format: a writer
writes arrays to files and gives back the checked `RecordingSpec` that reads
them. timeseries.basis `save()`, limelight's captured datasets and large
plots, and recordings made from Python all use it.

### 12.1 Using it

```python
with ss.RecordingWriter("results/run.h5") as out:          # one HDF5 file
    out.table("t", step="1 ms", start="2026-12-18T09:00:00Z",   # adds a column "time", nothing stored
              columns=[ss.Column("x", "double", unit="mm"), ss.Column("force", "double", unit="N")])
    out.write("t", {"x": xs, "force": forces})              # call as often as data arrives
    # out.table("t", ..., status=["force"]); out.write("t", {...}, status={"force": codes})
    # a stored x: out.table("t", x="time", columns=[ss.Column("time", "datetime"), ...])
spec = out.spec                                             # checked; also stored inside run.h5
```

- **Rows are written as they come**, in blocks of 65,536, so memory stays at a
  block whatever the size. The block checks (section 6) are computed on the
  way, so the spec is checked at no extra cost.
- **A file appears only when complete.** It is written as
  `.<name>.seriessource-tmp` (no template matches names starting with `.`) and
  renamed on `close()`; a reader never sees half a file.
- **A crash** leaves no file and no spec. Before creating its temporary file,
  a writer takes a lock on a separate `.<name>.seriessource-tmp.lock` and holds
  it while writing. The next writer in that folder removes only files named
  `.*.seriessource-tmp` whose lock it can take, so a writer running at the
  same time is not disturbed. On network file systems, where locks may not
  hold, two writers must not share a folder.
- **Telling them apart.** `ss.is_temporary(name)` is true of these names, and
  of the `.<name>.<12 hex digits>.part` a saved spec, a bundle or a JSON
  document is written to before it is renamed: a tool watching a folder for
  recordings passes over them.
- **The spec travels with the data.** In an HDF5 file it is stored inside, as
  the dataset `/seriessource.json` (a dataset, because HDF5 attributes are
  limited to 64 KB and a checked spec can be larger), naming its own file as
  `{"kind": "self"}`, so the file can be renamed; `ss.load("run.h5")` reads it.
  For CSV it is written beside the data as `run.ssrec`.
- **x:** `out.table(name, *, columns, x=None, step=None, start=None,
  gap_over=None, status=())`. Without `step=`, `x=` is the name of one of
  `columns`, written like any other column. With `step=` and `start=`, the
  table's x is evenly spaced and nothing is written for it, by the helpers'
  rule (7.7): `x=`, or by default the period of a calendar step, else
  `"time"`, names it; a column of `columns` with that name is the range's,
  else one is added, so `step="1 ms"` alone is seconds counted from 0.
  `gap_over=` is the table's `gapOver`.
- **Parts:** `out.part(name, *, step=None, start=None)` ends a table's
  current part, which must have rows, and begins its next: its x evenly
  spaced, `step=` and `start=` read as the table's x column, or, left out,
  stored x written with its rows. So a recording with pauses, or one whose
  blocks each have their own rate, is one table of several parts in one
  file. Each part is an extent (`rows`) of the table's datasets, its check
  the blocks that extent overlaps, the last ending with it (6.1); a stored x
  column's dataset holds the rows of its stored parts only. Parts are
  written to one HDF5 file: with a CSV, or with rollover (each file its own
  part), `part()` raises. A last part begun but given no rows is left out.
- **Tables**: a CSV file holds one table, and so does every file of a
  rolled writer; a second `table()` raises. HDF5 without rollover may hold
  any number, declared at any time. Status columns are declared with the
  table (`status=[...]`), since a CSV header cannot gain a column later.
- **Paths**: without rollover the path is the file (`.h5`, `.hdf5` or
  `.csv`), a `FileExistsError` if it exists unless `overwrite=True` (for a
  CSV, its `.ssrec` too). With rollover, a path not ending in one of those is
  a folder, whose name is the stem; rolled files never replace one, and
  `overwrite=` is refused.
- **Input**: numpy `datetime64` is taken as UTC; pandas date-times
  without a time zone are refused, with one converted; Python datetimes need
  a `tzinfo`, strings a `Z` or offset. A date column takes `datetime64[D]`,
  `date` or ISO text, never a date-time. Whole-number floats are accepted in
  integer columns; NaN and `None` mean no value. A double column's stored
  type is fixed by its first write (float32 only if given float32), and a
  later write it cannot hold exactly raises. A stored x column holds no NaN
  or infinity, and never decreases, within a write or across writes.
- **A failed write** that reached the file abandons the writer, removing the
  file (`out.spec` then raises); one failing on its first block changes
  nothing.

### 12.2 Options

| Option | Values | Default |
|---|---|---|
| `format` | `"hdf5"`, `"csv"` | from the file name; `"hdf5"` for a folder |
| `rollover` | none, `ss.EveryRows(n)`, `ss.Every("1 h")` (of data time) | none: one file |
| `name` | a pattern for rolled files, numbered: `"run-{n:06d}"` | `"{stem}-{n:06d}"` |
| `status_codes` | the codes of status columns (section 7.6); the spec gets `statusCodes` only if a table has status columns | `ss.VALID_ABSENT` |
| `hdf5` | `ss.Hdf5Options(compression="gzip", level=4)` | no compression |
| `csv` | `ss.CsvOptions(...)`, 12.4 | comma-separated, UTF-8, `.` decimals, a header, numbers exact |
| `sign` | callables, each given `signing_digest()` and returning a signature, applied to every spec written | none |

### 12.3 HDF5

- **Layout:** one 1-D dataset per column, `/<table>/<column>`, and its status
  codes at `/<table>/<column>.status`. A column is readable alone, by any
  HDF5 tool, and datasets grow as rows are written.
- **Stored types:** as given (`float32` stays `float32`), and as section 7.1
  ("Column types") for the other types, nullable ones included. A category column is stored as its integer codes, with
  its `categories` in the spec stored in the file; writing strings to it needs
  `categories` declared on its `ss.Column`, and a string not among them
  raises. No HDF5 enums are written.
- **Status:** rows written without `status=` get the first code meaning
  `valid` (`0` in `ss.VALID_ABSENT`); a recording with status codes but none
  meaning `valid` raises.
- **Compression:** `none` (the default), or `gzip` at a level from 1 to 9 with
  the shuffle filter, which every HDF5 library reads without plugins. LZF and
  other plugin filters are not offered, since a reader in another language
  may lack them (cache-format.md, issue 1). Compression does not change the
  spec or its checks, which hash values (section 6.1).
- **Chunks** are 65,536 rows, so one check block is one chunk to read.

### 12.4 CSV

The writer's CSV options are the reader's `format` (section 5.4), so the spec
it gives reads exactly what it wrote: `delimiter`, `quote`, `encoding`
(UTF-8), `decimal`, `header` (always written), and optionally a row of units
under the header (`unitsRow=True`, read back as `skipAfterHeader: 1`).

**Values are written so they read back exactly** (requirement 2):

| Column | Written as | Read back |
|---|---|---|
| `double` stored as `float64` | the shortest text that reads back to the same float64 (`repr`), as limelight writes now | exactly |
| `double` stored as `float32` | the shortest text that reads back, as float64, to the float32 value widened | exactly (as float64) |
| NaN, or no value in a nullable column | the `missing` text, unquoted: empty, or `NA` in a one-column file, where an empty line raises | NaN, NaT or `None` |
| ±infinity | `inf` / `-inf` | ±infinity |
| `integer`, `natural` | digits | exactly |
| `boolean` | `true` / `false` | exactly |
| `datetime` | ISO 8601 UTC with `Z`, to as many decimal places as the values need (up to 9) | exactly, to the nanosecond |
| `date`, `calendarPeriod` | ISO (`2024-01-15`, `2024-01`) | exactly |
| `text`, `category` | as they are, quoted when they hold the delimiter, a quote or a line end, or are empty (`""`) | exactly |

A category column with `categories` is written as its codes, which is what
section 7.1 reads; without, as text only, since a CSV reads back
strings. Status columns are headed `<column>.status`. There is no option to
round: output is always exact. A `datetime` without a time zone is refused
("give a time zone, or use `date`"), never taken as UTC; whether a
column is `nullable` is said by its `ss.Column`, never inferred from the
values.

### 12.5 Rollover

With `rollover`, the writer writes a series of files, each finished and
renamed into place when the next begins, and each holding its own spec. A
file's range keeps its run's `start` and `step` and gives its first row as
`startRow`, so its x is exact whatever the step; a stored x is in each
file. A writer stopped and started again begins a new run with a new range,
so the files leave a gap, not a join. `out.template` is the
`RecordingSpecTemplate` that reads them all (a glob of the HDF5 files, or of
the `.ssrec` files for CSV, each written after its data, with
`partsFromFiles` and `updates: "append"`). Another process follows the output as it follows a logger's
(section 11):

```python
with ss.RecordingWriter("results/rig/", rollover=ss.Every("1 h"), name="rig-{n:06d}") as out:
    out.table(...)
    while running:
        out.write("t", read_sensors())
out.template.save("results/rig.sstemplate")
```

- Rolling by data time (`Every`) cuts files at row times, so the same data
  always rolls the same way: at whole multiples of the duration from
  1970-01-01T00:00:00Z for moments, or from 0 for elapsed times, for an x of
  `datetime`s or of numbers in a time unit only (others use `EveryRows`); a
  period with no rows makes no file.
- Names are numbered, so they sort in time order, as a template reads them. A
  writer started in a folder that already has files
  continues `n` after the highest, and raises rather than overwrite a name.
- There is no `RollingWriter`: it is this writer with `rollover` set
 .
- **Names** hold `{n}` once (a decimal format such as `{n:06d}`), and may hold
  `{stem}`; numbering starts at 0. A name with `*`, `?` or a leading `.` is
  refused.
- **`partsFromFiles` templates** (section 8): each file's
  spec gives one checked part per table, with its `rowCount`; its tables,
  columns, `x`, `gapOver` and status codes (code and meaning) must match the
  template's, or `SpecError`; labels and units come from the template. A scan
  loads each file's spec and reads no data. Each part keeps its file's range.
  `drop="oldest"` is allowed whatever the x, since each file keeps its own
  range. When
  loaded confined, every file lies within the template's folder.

### 12.6 Optional caches (not built)

Nothing in sections 5 to 11 writes data. An optional cache of parsed CSV
columns (`.npy`, keyed by block hashes) would only save parsing time; it is
left until a measurement shows the need.

### 12.7 Writing images

The writer (section 12) writes an image in one call, to HDF5:

```python
with ss.RecordingWriter("results/map.h5") as out:
    out.image("height", heights, unit="m", label="Height",                       # heights: (300, 400) float64
              row_axis=ss.ImageAxis("north", unit="m", centres=ss.Range("29.95", "-0.1")),
              column_axis=ss.ImageAxis("east", unit="m", edges=east_edges))      # a numpy array of 401
spec = out.spec                                       # checked, with spec.images["height"]
```

- **`out.image(name, values, *, dtype=None, unit=None, label=None,
  description=None, categories=None, row_axis=None, column_axis=None)`**
  (`dtype=None`: `double` for float values, raising for others):
  `values` a 2-D numpy array, written whole as the dataset `/<name>/values`;
  an axis's `centres=` or `edges=` may be a numpy array, written as
  `/<name>/rowAxis` or `/<name>/columnAxis`, or an `ss.Range`. Each name
  is written once; a second `image()` of one name raises.
- **Types** are 12.1's for columns: a double image is stored as given
  (float32 only if given float32), and an integer or boolean array given
  without `dtype=` raises, saying to give it, rather than guess. A masked
  array raises, saying to fill it with NaN.
- **Storage** is the writer's: chunked, compressed only with
  `ss.Hdf5Options` (12.2), neither of which changes a check.
- **A CSV writer** and a writer with `rollover` raise `ValueError` on
  `image()` ("an image is written to one HDF5 file").


## 13. Other libraries, and the examples

- **lightspeed** plots specs: its reference is
  [python/README.md](../python/README.md), its examples
  [python/examples/seriessource](../python/examples/seriessource).
- **pfig**, the figure-package format, holds recordings as `.ssrec` files:
  [pfig/doc/pfig-format.md](../pfig/doc/pfig-format.md).
- **timeseries.basis** opens a spec as a recording (`Recording.open(spec)`)
  and saves through `RecordingWriter`; **limelight** names its datasets as
  `.ssrec` files. Each documents its own use.
- **The examples** are the interface, each level written first and run by
  the tests: [seriessource/examples](../seriessource/examples) (`l1` to
  `l4`). Where this document and an example differ, the example is right.
- **Why** a rule is as it is: [seriessource-decisions.md](seriessource-decisions.md).

## 14. Open questions

1. **Growing HDF5 files** (written with SWMR) and log rotation by renaming:
   not covered; `"append"` covers CSV and raw files only.
2. **More than two dimensions.** A column is one value per row; a
   multichannel dataset is one column per channel, and a 2-D array an
   `Array2D` and a recording's `images` (5.6, 7.8). Not covered: frame
   stacks and volumes (3-D), long or live spectrograms (more than the
   16,777,216-cell cap, or growing), large images in tiles, `contour`,
   RGB images drawn in colour, images of more than 8 bits a colour sample
   or of several pages, a status per cell, and one plane of a larger HDF5
   dataset.
