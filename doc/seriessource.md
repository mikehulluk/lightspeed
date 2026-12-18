# seriessource: one specification for recorded data

Status: **proposed** (2026-12-17; rewritten 2026-12-18 as the single
specification shared by lightspeed, timeseries.basis and limelight), not
built. Decisions are marked with their date; section 17's questions are open.
Design before code, as for [rolling-series.md](rolling-series.md).

## 1. What it is for

Three projects read recorded data, and each has its own idea of a source:

| | lightspeed | timeseries.basis | limelight |
|---|---|---|---|
| Names a source by | `SourceSpec`: an HDF5 path, dataset names, `x0` / `dx` | `Recording.open()` on its own HDF5 layout, or `open_dataset()` | a Dhall `Source`: `csv` or `hdf`, with an `Index`, `ArraySchema`s, status codes, local / remote / bundled files |
| Knows it changed by | path, size, modification time, then a hash of the data | the recording's `id`, size, modification time | SHA-256 of files, written but checked only for HDF5 files outside a package |
| Growing data | in memory only (rolling-series.md) | not at all | not at all |

**seriessource** replaces all three with **one specification**: a JSON form
(primary, decided 2026-12-18), with Dhall types that mirror it field for field
so limelight's manifests stay Dhall (decided 2026-12-18). It is a superset of
everything each project could say (decided 2026-12-18), and it reads data
**from the files as they are, with no intermediate write** (requirement 1).

## 2. What it is not

- **Not a plotting or analysis library.** No pyramids, windows or statistics.
- **Not a package format.** limelight's packages (`.limelight`, `.llds`,
  `.pfig` and their folder and `.local` forms) stay limelight's: containers
  that hold specs and the files they name.
- **Not the live stream of rolling-series.md**, which is samples appended in
  memory by the process that draws them. The two meet in section 13.3.

## 3. Requirements

1. **Specify, never convert.** HDF5, `.npy`, raw binary and CSV files are read
   where they are. **Reading a spec writes nothing**; a cache may only make
   reads faster (decided 2026-12-18).
2. **Same values, or raise.** Reading a spec gives the same values every time,
   or raises `SourceChangedError`. Never different values without saying so
   (section 6).
3. **Nothing lost.** Every feature of limelight's v1 sources, and of its
   planned v2 (language-v2.md), is expressible (section 15 lists them).
4. **CSV: many columns in one pass.**
5. **From scratch or incremental.** A folder of files that grows can be read
   whole, or for only what is new; reading in increments, however they fall,
   gives the same rows as reading once.
6. **One form per object.** Every object has exactly one JSON form, read back
   to an equal object, and one Dhall type whose `dhall-to-json` is that form.
   Tests check both.
7. **Identity.** Every array and every spec can say what it is, so caches
   built from it (lightspeed pyramids, timeseries.basis stored results,
   limelight's packages) are found again and thrown away when stale.
8. **Several processes** can read, scan and follow the same files at once.
9. **Few dependencies.** numpy and filelock; h5py for HDF5, as an extra.

## 4. Three levels

| Level | Python | Says | Names files by |
|---|---|---|---|
| 1 | `ArraySpec` | how to pull one 1-D array out of a file | exact paths or URLs |
| 2 | `RecordingSpec` | tables of named, typed columns, each table sharing an index, in parts | exact paths or URLs, through level-1 specs |
| 3 | `RecordingSpecTemplate` | how to scan a folder and produce a `RecordingSpec` | patterns |

Decided 2026-12-18. Each is a value: made once, never changed. Opening one
gives a reader; the spec itself is only a description. **The state of an
incremental read is a `RecordingSpec`**: the spec of what was read.

lightspeed, timeseries.basis and limelight all take a `RecordingSpec` as their
input (decided 2026-12-18), never a format-specific source.

### 4.1 Rules for every JSON form

- **Tagged.** Every object that is one of several kinds has a `"kind"` field,
  as language-v2.md plans for limelight: `{"kind": "hdf5", ...}`. No form is
  recognised by which fields it happens to have.
- **camelCase** field names, as limelight's: `sizeBytes`, `rowCount`.
- **Optional means optional.** A reader treats a missing field and `null` the
  same (so `dhall-to-json` output reads), and `to_json()` writes only what was
  set, never a default it filled in.
- **Paths** are relative to the folder of the file the JSON is in, or
  absolute, written with `/` on every system.
- **`"seriessource": 1`** heads every document: the version of the forms.
- **Exact times.** Moments are ISO 8601 text to the nanosecond, and steps a
  whole number or fraction with a unit (`"1/3 s"`): never floats.
- **Canonical form** for hashing: RFC 8785 (JSON Canonicalization Scheme),
  which fixes key order and number formatting across languages.

### 4.2 Errors

All raise one of: `SpecError` (the spec is malformed or inconsistent),
`SourceMissingError` (a file is not there, or a remote file not downloaded),
`SourceChangedError` (a file is not what the spec says), and its subclass
`SourceRewrittenError` (a template's promise was broken: section 11.2).

## 5. Level 1: `ArraySpec`

### 5.1 Files

Every level-1 spec names a file:

| Python | JSON | Meaning |
|---|---|---|
| `"run.h5"` or `ss.Path("run.h5")` | `{"kind": "path", "path": "run.h5"}` | a file on this computer |
| `ss.Path("run.h5", sha256=..., size_bytes=...)` | `{"kind": "path", "path": "run.h5", "sha256": "...", "sizeBytes": 1048576}` | the same, checked whole |
| `ss.Url("https://...", sha256=..., size_bytes=...)` | `{"kind": "url", "url": "https://...", "sha256": "...", "sizeBytes": 1048576}` | downloaded when needed; `sha256` and `sizeBytes` required |

- A URL must be `https`, with a host and no user name or password. A download
  is kept only if it is exactly the declared bytes. Where it is kept, and
  whose hosts are trusted, is the reader's setting (limelight keeps its
  Allowed and Blocked hosts, section 15.3). A file not downloaded raises
  `SourceMissingError`, which a viewer shows as "not downloaded".
- limelight's three locations are all `path` or `url` (section 15.2).

### 5.2 Kinds

| Kind | Python | Fields (optional in *italics*) |
|---|---|---|
| `hdf5` | `ss.Hdf5(file, "/x")` | `file`, `dataset`; *`column`* (of a 2-D dataset), *`field`* (of a compound dataset), *`labels`* (a dataset of label strings that integer codes index, for text and category columns), *`rows`*, *`check`* |
| `npy` | `ss.Npy(file)` | `file`; *`rows`*, *`check`* |
| `raw` | `ss.Raw(file, dtype="<f4")` | `file`, `dtype`; *`offset`* (bytes), *`stride`* (bytes from one value to the next, for interleaved columns), *`rows`*, *`check`* |
| `csv` | `ss.CsvColumn(file, "Force (N)")` | `file`, `column` (a name, or a number when there is no header); *`dtype`*, *`store`* (`float32` to parse numbers to float32 rather than float64), *`format`*, *`bytes`*, *`check`* |
| `memory` | `ss.Memory(values)` | no JSON form: `to_json()` raises, saying to bundle it first (section 12.8) |

- **`rows: [start, end]`** takes those rows; left out, all of them.
- **`bytes: [start, end]`** (CSV) takes the records in that byte range. `start`
  is the first byte after the header (or after an earlier record); `end` is
  just after a record's line end. Left out: from after the header to the end
  of the last complete record. A range that does not start and end on record
  boundaries raises when read.
- A raw file's last value, if its bytes are not all there, is not a row.

### 5.3 Data types

The column types are limelight's `DataType`:
`text | category | integer | natural | double | boolean | date | datetime | calendarPeriod`.
For a CSV column, `dtype` (default `double`) says how to parse the text:

| `dtype` | CSV text | An empty cell |
|---|---|---|
| `double` | a decimal number (`format.decimal` may be `,`) | NaN |
| `integer`, `natural` | a whole number | raises, unless the column is `nullable` (then NaN, as a float) |
| `boolean` | `true` / `false` | raises, unless `nullable` |
| `text`, `category` | as it is | absent |
| `date` | ISO 8601 date | raises, unless `nullable` |
| `datetime` | ISO 8601 date and time; without an offset, UTC | raises, unless `nullable` |
| `calendarPeriod` | an ordinal (section 7.2) | raises, unless `nullable` |

A cell that does not parse raises, naming the file, line and column.

### 5.4 CSV format

`"format"` (optional) is one object: `delimiter` (default `,`), `quote`
(default `"`), `encoding` (`utf-8`, the default, or another that keeps ASCII
bytes as they are, such as `latin-1`; others raise, because records are found
by their bytes), `decimal` (default `.`), `skipLines` (lines before the
header), `header` (default `true`), `skipAfterHeader` (lines after it, such as
a row of units), and `missing` (the text that means no value, default empty).
A UTF-8 byte-order mark is skipped. A header with a name twice raises if that
name is asked for. A record with fewer fields than the header raises.

## 6. Checks

A check says what bytes an array had when the spec was made. Requirement 2
rests on them.

### 6.1 Kinds

| Check | On | JSON | Catches |
|---|---|---|---|
| whole file | the `file` | `"sha256"` and `"sizeBytes"` on a `path` or `url` | any change to the file |
| blocks | the array | `"check": {"kind": "blocks", "blocks": [[end, rows, "sha256 hex"], ...]}` | any change to the bytes of a block read |
| stat | the array | `"check": {"kind": "stat", "sizeBytes": ..., "mtimeNs": ...}` | any change to the file, appends included |
| none | | (left out) | changes while the file is open (6.3) |

**Blocks** split an array's bytes into blocks of 65,536 rows (the last
shorter). Each entry is where the block ends (a byte offset for CSV and raw, a
row for HDF5 and `.npy`), how many rows it holds, and a SHA-256: for CSV, of
the bytes of its records (the header's bytes are a first entry with 0 rows);
for raw files, of its bytes; for HDF5 and `.npy`, of its values as
little-endian bytes of their stored type, so compression, chunking and byte
order in the file do not change a check. When an array has more than 1024 blocks, neighbours are joined in
pairs, a joined block's hash being the SHA-256 of its halves' two hashes, so
joining needs no reading.

### 6.2 When checks are verified

- **Whole file:** before the first read, by hashing the file (the digest is
  kept in a small cache keyed by path, size and modification time, as
  limelight does, so an unchanged file is hashed once).
- **Blocks:** every block, every time it is read, before any of its values are
  given out. Reading a few rows reads and checks their block (65,536 rows), not
  the whole array. A block that does not match raises `SourceChangedError`.
- **Stat:** when the file is opened, and again before each read.

So a checked spec gives its values or raises: there is no moment at which a
changed byte is handed out.

### 6.3 Without a check

The file is read as it is when it is opened. Its size, modification time and
inode are recorded then, and any later read raises if they have changed. A
CSV read without `bytes` stops before a last record without its line end only
if the file is still growing at that moment (its size changed while being
read); a finished file's last record is a row. This is weaker than a check -
two opens can give different values - and is meant for files that are
finished: `spec.checked()` reads the files once and returns the spec with
`blocks` checks added. A spec that is signed, or made by a scan, is always
checked.

### 6.4 The blocks are also the CSV row index

A block entry says where its rows end in the file, so `read_range(i, j)` on a
checked CSV seeks to the block holding row `i` and parses at most 65,535 rows
it does not return. No first pass is needed to find rows, in any process. An
unchecked CSV builds the same index in memory on its first pass.

### 6.5 Reading one

```python
force = ss.CsvColumn("trial-07.csv", "Force (N)")
with force.open() as array:          # an ArraySource
    array.length
    array.read_range(0, 1000)
    array.iter_blocks(65536)
```

`ArraySource` (`length`, `dtype`, `read_range`, `iter_blocks`, `close`) moves
here from lightspeed unchanged, as does `StatusMap`; lightspeed re-exports
them. Identity is a separate protocol, `IdentifiedArray` (`identity()`), so
existing `isinstance(x, ArraySource)` checks keep passing.

## 7. Level 2: `RecordingSpec`

### 7.1 Shape

```json
{"seriessource": 1,
 "id": "rig",
 "title": "Rig, 18 December",
 "provenance": {"origin": "Lab 2", "releaseDate": "2026-12-18", "url": "https://..."},
 "statusCodes": [{"code": 0, "meaning": "valid", "label": "ok"},
                 {"code": 9, "meaning": "absent", "label": "dropped", "marker": "cross", "color": "red"}],
 "tables": [
   {"name": "fast",
    "index": {"kind": "regularTime", "start": "2026-12-18T09:00:00Z", "step": "1 ms"},
    "columns": [{"name": "x", "dtype": "double", "unit": "mm"},
                {"name": "force", "dtype": "double", "unit": "N", "label": "Force"}],
    "parts": [{"arrays": {"x": {"kind": "hdf5", "file": {"kind": "path", "path": "run.h5"}, "dataset": "/x"},
                          "force": {"kind": "hdf5", "file": {"kind": "path", "path": "run.h5"}, "dataset": "/force"}},
               "status": {"force": {"kind": "hdf5", "file": {"kind": "path", "path": "run.h5"}, "dataset": "/force_status"}}}]}],
 "signatures": []}
```

| Field | Meaning | From |
|---|---|---|
| `id` | the recording's name; limelight references are `id['column']` | limelight |
| `title`, `provenance`, `signatures` | optional; as limelight's | limelight |
| `statusCodes` | what status codes mean, for every column of every table | limelight |
| `tables` | at least one | both |

**A table** is columns that share an index, as a limelight source is: `name`,
`index` (section 7.2), `columns` (in order: limelight's `ArraySchema`, `name`,
`dtype`, and optional `label`, `unit`, `description`, `nullable`, default
false), and `parts`. Column names are unique across the recording, so a
reference names a column without its table. A recording sampled at two rates
has two tables.

**A part** is consecutive rows of every column of its table: `arrays` maps
each column to a level-1 spec (every column must be given, and all must have
the same number of rows, or opening raises), `status` (optional) maps a
column to a level-1 spec of integer codes as long as it, `rowCount` (optional,
written by a scan) and `index` (optional, section 7.3). A part whose columns
come from several files is allowed: the arrays name their own files.

### 7.2 Time: `start`, `step` and `column`

Decided 2026-12-18. A table says when its rows are in one of two ways:

1. **Evenly spaced:** a `start` and a `step`. Row n is at `start + n × step`.
2. **Not evenly spaced:** a `column` of the table that holds each row's time.

| `kind` | Fields | Row n is at |
|---|---|---|
| `regularTime` | `start`, `step` | start + n × step |
| `irregularTime` | `column`; `unit` and `start` if the column holds numbers; optional `gapOver` | the column's value (a date-time), or start + the column's value in `unit` |
| `regularCalendar` | `start` (a period), `step` (periods); optional `renderAnchor` | the period start + n × step |
| `irregularCalendar` | `column`; `unit` if the column holds dates; optional `renderAnchor` | the period the column names |
| `regularInt`, `regularFloat` | `start`, `step`; optional `unit` | start + n × step |
| `irregularArray` | `column`; optional `unit` | the column's value |
| `none` | | n |

```json
{"kind": "regularTime",       "start": "2026-12-18T09:00:00Z", "step": "1 ms"}
{"kind": "regularTime",       "start": "0 s",                  "step": "2500 us"}
{"kind": "irregularTime",     "column": "time"}
{"kind": "irregularTime",     "column": "seconds", "unit": "s", "start": "2026-12-18T09:00:00Z"}
{"kind": "regularCalendar",   "start": "2024-01",              "step": "1 month"}
{"kind": "irregularCalendar", "column": "day"}
```

- **`start`** of a time index is a moment (ISO 8601 in UTC, ending `Z`, with up
  to nine decimal places of seconds) or an elapsed time (`"0 s"`). A moment
  puts the data on a clock (drawn on a UTC axis); an elapsed time puts it on a
  stopwatch (drawn as plain numbers). Python: `start="2026-12-18T09:00:00Z"`.
- **`step`** is a whole number or a fraction and a unit: `"1 ms"`,
  `"2500 us"`, `"1/3 s"`; units `ns`, `us`, `ms`, `s`. It is kept exactly, never
  as a float.
- **A time `column`** is a column of the same table: `datetime` (each value a
  moment; no `start` or `unit`), or numbers in `unit`, counted from `start`
  (default `"0 s"`). A column of Unix times is numbers in `s` with
  `start: "1970-01-01T00:00:00Z"`.
- **Calendar** indexes are for readings that stand for a whole period: daily,
  weekly, monthly, quarterly or yearly. `start` is written as the period:
  `"2024-01-15"` (day), `"2024-W03"` (week), `"2024-01"` (month), `"2024-Q1"`,
  `"2024"`; `step` as `"1 day"`, `"1 month"` and so on. A calendar column holds
  `calendarPeriod` values written the same way, or `date`s with a `unit`.
  `renderAnchor` (`periodStart`, the default, `periodMidpoint` or `periodEnd`)
  says where in its period a reading is drawn.
- **`gapOver`** (irregularTime, from limelight's planned SES-C2): a duration
  (`"5 s"`); a longer step between rows is drawn as a gap, not a line.
- Values of a time or calendar column must not decrease, within a part or from
  one part to the next; reading raises where they do.

### 7.3 Parts and time

A part's rows follow on from the previous part's, as if the parts were one
array: with `regularTime`, the first row of part 2 is one `step` after the
last row of part 1.

A part may give **its own `start`**: its rows then begin again from there,
with the table's step or unit. That is how a recording restarts, a second
file begins at its own moment, or a pause becomes a gap:

```json
"parts": [{"arrays": {...}},
          {"start": "2026-12-18T10:06:40Z", "arrays": {...}}]
```

Rows also have a **position**: their number counting through the parts from
0. Positions say only how far a read has got (`after`, section 10); they never
say when a row happened.

### 7.4 Reading one

```python
recording = spec.open()                   # checks columns, counts, status codes; nothing written
table = recording.table_of("force")
for piece in table.pieces():
    piece.positions                       # (first, end)
    piece.index                           # the index that places these rows
    piece.arrays["force"]                 # an ArraySource
    piece.status.get("force")             # an ArraySource of codes, or None
```

Opening checks what can be checked without reading values: every column has
an array in every part; counts agree (from `rowCount`, shapes or blocks);
status codes are unique, have labels, and at most 30 mean `absent`; status is
given only for a recording with status codes; HDF5 datasets exist with the
right shape. Values are checked as they are read: an undeclared status code,
a decreasing coordinate, a cell that does not parse.

All the CSV columns of a part that share a file, range and format are parsed
in one pass (requirement 4).

### 7.5 Identity

Two digests, as limelight's dataset packages have, over RFC 8785 canonical
JSON:

- **`dataSha256`**: what values depend on: each table's index, column names
  and dtypes, and for each array its kind, what it selects (dataset, column,
  field, CSV column name and format) and its blocks' row counts and hashes.
  Never file paths, URLs, byte offsets or ranges, so a file copied, moved or
  bundled keeps its identity. An array checked only as a whole file has its
  blocks computed when its identity is first asked for (once, then kept in the
  digest cache). An unchecked array contributes its resolved path, size and
  modification time, so it has an identity only on this computer. Not `id`, `title`, labels, units,
  descriptions, provenance, status labels, markers or colours, or signatures:
  correcting a unit does not make a cache or a figure stale.
- **`contentSha256`**: the whole spec.

**Signatures** (limelight's `DocumentSignature`, Ed25519 over the raw digest)
sign `dataSha256`. A spec can be signed only if every array is checked, so a
signature covers the data without the signer re-reading it, and a reader
verifies it without downloading anything.

## 8. Level 3: `RecordingSpecTemplate`

A template is a `RecordingSpec` whose parts are made by a rule:

```json
{"seriessource": 1,
 "kind": "template",
 "files": {"glob": "/data/rig/run-*.csv", "order": "name"},
 "updates": "append",
 "check": "blocks",
 "id": "rig",
 "statusCodes": [],
 "tables": [{"name": "t",
             "index": {...},
             "columns": [...],
             "part": {...a level-2 part, with "{file}" for the file...}}]}
```

- **`files`**: a `glob` (`*`, `?`, `**`). `order` is `"name"` (numbers in names
  compared as numbers: `run-9.csv` before `run-10.csv`; the default) or
  `"mtime"` (not allowed with `updates: "append"`, where a late write would
  reorder files).
- **`part`**: one level-2 part, with placeholders in file paths: `{file}` (the
  matched file), `{stem}` (its name without the extension) and `{dir}` (its
  folder). So `"{dir}/{stem}.status.csv"` pairs each log with a file beside it.
  Python: `ss.FILE`, `ss.STEM`, `ss.DIR`.
- **`updates`**: section 11.2. Default `"none"`.
- **`check`**: `"blocks"` (default), `"file"` (whole-file SHA-256; not with
  `"append"`), or `"stat"` (not with `"append"`, since every append changes
  the size).
- **`drop`** (optional): `"oldest"` lets a logger delete its oldest files
  (section 11.2).

## 9. Scanning

```python
spec = template.scan()                    # from scratch
spec = template.scan(since=previous)      # incremental: previous, plus what is new
```

`scan` is a pure function of the template, the files and `previous`. It
writes nothing. For each file, in order:

- **A new file** gives a new part, with all its complete records (CSV) or rows.
- **A file that grew** (`updates: "append"`) extends **its own part**: its
  `bytes` (or `rows`) end moves on, and blocks are added to its check. One
  file is one part, however often it is scanned, so a log followed every second
  makes one part, not 86,400 a day.
- **A last record without its line end** is left for the next scan, unless a
  newer file exists (the logger has moved on), when it is a row.
- A CSV scan reads every new byte to find record ends, so its block hashes
  cost nothing more.

**Before adding anything, `scan(since=previous)` checks `previous` cheaply:**
each file still exists, is at least as long as what `previous` covers, and the
last block `previous` holds for it still hashes the same. A change further
back is caught when that block is next read (section 6.2).

## 10. Comparing specs: `after`

```python
new = spec.after(previous)   # a RecordingSpec of the rows of spec past previous, by position
```

- By position, table by table. `previous` must be a prefix of `spec`: every
  block both hold must have the same hash, which is compared without reading.
  Otherwise it raises `SourceRewrittenError`.
- **Dropped rows:** if `spec` no longer holds rows at the start that `previous`
  held (`drop: "oldest"`), `after` still works: positions do not change when
  rows are dropped. If rows that `previous` had **not** reached were dropped,
  it raises `RowsLostError`: a follower that fell behind is told, not left to
  skip rows silently.

## 11. Following

### 11.1 A follower

A follower turns new rows into its own output. **Its state belongs to that
output** (decided 2026-12-18): it records how far the output has got, so it
lives where the script says, normally beside the output, and is deleted with
it.

```python
with template.follow(state="results/peaks.state.json") as new:   # a path, required
    if new.from_scratch:
        peaks.clear()
    for piece in new.spec.open().table_of("force").pieces():
        peaks.extend(find_peaks(piece.arrays["force"], first=piece.positions[0]))
    peaks.save("results/peaks.csv")
# the state is saved here, only if the block did not raise
```

`follow(state=path)` takes the lock `path + ".lock"`, loads the spec saved at
`path`, runs `template.scan(since=saved)`, gives
`new.spec = scanned.after(saved)`, and when the block succeeds saves `scanned`
at `path`, to a temporary name and renamed.

- **No shared folder, no names.** Two scripts, or two outputs of one script,
  give two paths, so they cannot share a position by accident.
- **To start again, delete the output and its state together.**
  `new.from_scratch` and `new.reason` say why a read starts from scratch:
  `"first"` (no state file), `"replaced"` (`updates: "replace"` and the files
  changed), or `"asked"` (`follow(..., from_scratch=True)`).
  `follow(..., expect_state=True)` raises rather than start from scratch when
  the state file is missing, for output that must not be rebuilt by accident.
- **The same script, run twice at once**, uses the same path: the second waits
  for the lock, or with `wait=False` raises `FollowerBusyError`.
- **Lost updates are checked, not only locked against.** Saving checks that the
  state file is still the version that was loaded, and raises
  `FollowerConflictError` otherwise. This catches a second process where locks
  do not hold (network file systems), and a script that saved state by hand.
  Locks are lightspeed's (cache-format.md, section 7): `flock` /
  `msvcrt.locking` through filelock, let go when the process ends.
- **The state must name the same template.** A state file saved for another
  template (another `dataSha256`) raises, rather than being read as a position
  in these files. A template whose title or units change keeps its state.
- If the block raises, nothing is saved; the same rows come next time. A crash
  after the output is saved but before the state is gives the same rows again;
  each piece carries its positions, so output that records its last position
  skips them.
- **An output can hold its own state:** an output written as a
  `RecordingSpec` (section 12) can keep the spec it was built from
  inside it, so output and state cannot drift apart.

**Without a state file:** a caller that holds its own spec reads
incrementally with `template.scan(since=my_spec)` and `.after(my_spec)`,
writing nothing (requirement 1).

### 11.2 What files may do: `updates=`

Decided 2026-12-17.

| `updates` | Files may | A scan with `since` |
|---|---|---|
| `"none"` (default) | not change | raises `SourceChangedError` if anything changed or appeared |
| `"append"` | grow at the end; new files may appear after the last one | extends parts and adds new ones: **incremental** |
| `"replace"` | change in any way | gives a fresh spec when anything changed: **from scratch** |

Under `"append"`, these raise `SourceRewrittenError`, naming the file: a file
shorter than `previous` covers, or whose last block changed; a new file that
sorts before one already read; a file in `previous` that is gone, unless the
template has `drop: "oldest"` and only files before every remaining one went.

## 12. Writing

The same specification is the output format (decided 2026-12-18): a writer
writes arrays to files and gives back the checked `RecordingSpec` that reads
them. timeseries.basis `save()`, lightspeed's `write_series`, limelight's
captured datasets and large plots, and recordings made from Python all use it.

### 12.1 Using it

```python
with ss.RecordingWriter("results/run.h5") as out:          # one HDF5 file
    out.table("t", time=ss.RegularTime(start="2026-12-18T09:00:00Z", step="1 ms"),
              columns=[ss.Column("x", "double", unit="mm"), ss.Column("force", "double", unit="N")])
    out.write("t", {"x": xs, "force": forces})              # call as often as data arrives
spec = out.spec                                             # checked; also stored inside run.h5
```

- **Rows are written as they come**, in blocks, so memory stays at a block
  whatever the size. The block checks (section 6) are computed on the way, so
  the spec is checked at no extra cost.
- **A file appears only when complete.** It is written under a temporary name
  and renamed on `close()`; a reader never sees half a file. (CSV can be
  written in place instead: 12.4.)
- **A crash** leaves no file and no spec: the temporary file is removed when
  the writer is next run in that folder, or by hand.
- **The spec travels with the data.** In an HDF5 file it is stored inside, as
  the dataset `/seriessource.json` (a dataset, because HDF5 attributes are
  limited to 64 KB and a checked spec can be larger); opening the file with
  `ss.open("run.h5")` reads it. For `.npy` and CSV, and optionally for HDF5,
  it is written beside the data as `run.recording.json`.

### 12.2 Options

| Option | Values | Default |
|---|---|---|
| `format` | `"hdf5"`, `"npy"`, `"csv"` | from the file name; `"hdf5"` for a folder |
| `rollover` | none, `ss.EveryRows(n)`, `ss.EveryBytes("1 GB")`, `ss.Every("1 h")` (of data time), `ss.EveryCalendar("day", time_zone=...)` | none: one file |
| `name` | a pattern for rolled files: `"run-{n:06d}"`, `"run-{start:%Y%m%d-%H%M%S}"` | `"{stem}-{n:06d}"` |
| `spec` | `"inside"` (HDF5), `"beside"`, or both | `"inside"` for HDF5, `"beside"` otherwise |
| `block_rows` | rows per check block and per HDF5 chunk | 65,536 |
| `hdf5` | `ss.Hdf5Options(...)`, 12.3 | |
| `csv` | `ss.CsvOptions(...)`, 12.4 | |
| `sign` | signers, as limelight's | none |

### 12.3 HDF5

- **Layout:** one 1-D dataset per column, `/<table>/<column>`, and its status
  codes at `/<table>/<column>.status`. A column is readable alone, by any
  HDF5 tool, and datasets grow as rows are written.
- **Stored type:** as given (`float32` stays `float32`); `column.dtype` says what
  it means. Text and category columns are stored as integer codes in the
  column's dataset plus the distinct labels in `/<table>/<column>.labels`; the
  level-1 spec names both (`"labels"` on an `hdf5` array).
- **Compression:** `none` (the default), or `gzip` at a level from 1 to 9 with
  the shuffle filter, which every HDF5 library reads without plugins. LZF and
  other plugin filters are not offered, since a reader in another language
  may lack them (cache-format.md, issue 1). Compression is a setting of the
  file only: the spec and its checks are the same either way, because block
  checks hash the **values** (little-endian bytes of the stored type), not the
  file's bytes.
- **Chunks** are `block_rows` long, so one check block is one chunk to read.

### 12.4 CSV

The writer's CSV options are the reader's `format` (section 5.4), so the spec
it gives reads exactly what it wrote: `delimiter`, `quote`, `encoding`
(UTF-8), `decimal`, `header` (always written), and optionally a row of units
under the header (`unitsRow=True`, read back as `skipAfterHeader: 1`).

**Numbers are written so they read back exactly** (requirement 2):

| Column | Written as | Read back |
|---|---|---|
| `double` stored as `float64` | the shortest text that reads back to the same float64 (`repr`), as limelight writes now | exactly |
| `double` stored as `float32` | the shortest text for the float32 value; the spec's array says `"store": "float32"` | exactly, parsed to float32 |
| NaN | the `missing` text (empty) | NaN |
| ±infinity | `inf` / `-inf` | ±infinity |
| `integer`, `natural` | digits | exactly |
| `boolean` | `true` / `false` | exactly |
| `datetime` | ISO 8601 UTC with `Z`, to as many decimal places as the values need (up to 9) | exactly, to the nanosecond |
| `date`, `calendarPeriod` | ISO (`2024-01-15`, `2024-01`) | exactly |
| `text`, `category` | as they are, quoted when they hold the delimiter, a quote or a line end | exactly |

- **Fewer digits on purpose:** `CsvOptions(decimals=6)` or
  `significant=6` writes rounded numbers. That loses precision, so the writer
  names it in the spec's column `description` unless told not to, and the
  checks describe what was written: reading gives the rounded values, every
  time.
- **Live CSV:** `CsvOptions(live=True)` appends to the real file as rows
  arrive (whole lines, flushed each `write`), instead of renaming it at the
  end, so other processes follow it as they follow any logger's CSV
  (section 9). The spec is written when the writer closes; followers use a
  template meanwhile.

### 12.5 `.npy`

One file per column per part (`run.x.npy`, `run.force.npy`), with the header
written when the file is closed. Plain, fast and readable by numpy alone; for
many columns, HDF5 makes fewer files.

### 12.6 Rollover

With `rollover`, the writer writes a series of files, each finished and
renamed into place when the next begins, and each carrying its own spec with
its own `start`, so it places itself in time. `out.template` is the
`RecordingSpecTemplate` that reads them all (a glob of the names), so another
process follows the output as it follows a logger's (section 11):

```python
with ss.RecordingWriter("results/rig/", rollover=ss.Every("1 h"), name="rig-{start:%Y%m%d-%H}") as out:
    out.table(...)
    while running:
        out.write("t", read_sensors())
out.template.save("results/rig.template.json")
```

- Rolling by data time (`Every`, `EveryCalendar`) cuts files at row times, so
  the same data always rolls the same way. `EveryCalendar("day")` needs a time
  zone to say when a day starts (section 17).
- Names must sort in time order (`{n:06d}` or a date), because a template reads
  files in name order.
- `RollingWriter` (kept 2026-12-17) is this writer with `rollover` set.

### 12.7 Optional caches (deferred)

Nothing in sections 5 to 11 writes data. An optional cache of parsed CSV
columns (`.npy`, keyed by block hashes) would only save parsing time; it is
left until a measurement shows the need (review, 2026-12-18).

### 12.8 Bundling

A spec may point anywhere: at files on disk, at URLs, at arrays in memory.
**Bundling** gathers what it points at into one folder, so the folder can be
moved, shared or packaged. It is the one place memory arrays are written to
disk (decided 2026-12-18).

```python
bundled = ss.bundle(spec, "figure.limelight/data/", files="copy")
```

`bundle` returns a new spec whose arrays all name files inside the folder, by
relative paths, all checked:

| Array | `bundle` |
|---|---|
| `memory` | written through `RecordingWriter`: one HDF5 file per table (12.3); each `Memory` becomes an `Hdf5` array |
| a file, `files="copy"` (default) | copied as it is: a CSV stays a CSV, nothing is converted |
| a file, `files="reference"` | left where it is, with its `sha256` and `sizeBytes` (limelight's `.local` packages) |
| a file, `files="convert"` | rewritten into the folder's HDF5, for faster reads |
| part of a file (`bytes` or `rows`) | only what the spec uses is copied: for a CSV, its header and the range read, so a log still growing is frozen at what was read |
| a `url`, `remote="keep"` (default) | left as a URL |
| a `url`, `remote="download"` | downloaded and copied in |

- Files named by several arrays are copied once. Two different files with the
  same name are given different names in the folder.
- Every copied byte is checked against the spec's checks on the way; a file
  that changed raises `SourceChangedError`, and nothing is left half-bundled
  (the folder is built under a temporary name and renamed).
- **Identity:** copying keeps `dataSha256` (section 7.5), so caches and
  signatures still apply to the bundle. Converting changes it, since a CSV's
  checks hash its text and HDF5's its values: a converted file is a new
  source (decided 2026-12-18).
- limelight's `LL bundle`, saving a figure, and writing a dataset package all
  call `bundle` (section 15.2).

## 13. How the libraries use it

### 13.1 timeseries.basis

- `Recording.open(spec)` (a `RecordingSpec`, or its JSON file) makes one
  channel per column; each run of parts (section 7.3) is a segment, its
  `TimeBase` from the table's time: `regularTime` with a moment as `start`
  gives a `RegularGrid` on a `TimeAnchor` at that moment; `irregularTime` an
  `IrregularGrid`. Reanchoring (`reanchor_timebase()`) is a way of viewing
  times, not data: a reanchored series is saved from its real start, and
  reanchored again after it is read (decided 2026-12-18). Other index kinds raise, saying timeseries.basis analyses
  time. A `start` that is an elapsed time (`"0 s"`) needs an anchor from the
  caller.
- Its own HDF5 files still open: reading one makes a `RecordingSpec` of `hdf5`
  arrays. `open_dataset()` is replaced by a one-part spec.
- It reads rows in any order (`sosfiltfilt` reads the end first;
  `resample_to` reads scattered rows); blocks make that cheap for CSV too.
  Irregular coordinates are read whole into memory, as `IrregularGrid` holds
  them today.
- Workspace results are keyed by `dataSha256` of their inputs, which does not
  change when a checked file is moved.
- `large_plots.py` passes the spec on to lightspeed in place of HDF5 datasets.
- `save()` writes through `RecordingWriter` (section 12): one HDF5 file with its
  spec inside. Its present files still open (above).

### 13.2 lightspeed

- `plot_series(ax, spec, column="force", axis=...)` and `SeriesView(spec,
  column)`: lightspeed opens the spec, builds a pyramid per part's array from
  its `ArraySource`, keyed by the array's identity (its block hashes when
  checked), and places each part as a `SeriesPiece` from its index. `axis` says
  how index values map to x (relative units, UTC days, calendar ordinals), as
  limelight's `time_axis_affine` does now; calendar indexes work for any file.
- `SourceSpec`, `build_or_get_cache(spec)`, `SeriesView(handle, spec)` and
  `ZoomSync` stay as thin wrappers that make a one-column `RecordingSpec`.
- Keying caches by identity changes the memo key, which cache-format.md defines
  across implementations: a memo version 2 and a cache-format note.
- The chunk size is a reader setting, not part of the spec (section 15.4).
- `write_series` becomes a call to `RecordingWriter`.

### 13.3 lightspeed, files that grow

A follower gives new pieces; finished blocks get ordinary pyramids, and a
growing part's pyramid is rebuilt from its new blocks (cache schema 4, with
rolling-series.md section 8). A `RollingSeries` takes regular times only, so a
live plot of an irregular CSV draws per-part pyramids rather than appending to
one.

### 13.4 limelight

Section 15.

## 14. Examples

All proposed API; none of it runs yet.

**1. Plot one HDF5 dataset.**

```python
spec = ss.RecordingSpec.one_column("force", ss.Hdf5("/data/run.h5", "/force"),
                                   index=ss.RegularTime(start="0 s", step="1 ms"))
lightspeed.plot_series(ax, spec, column="force")
```

**2. Several columns of a finished CSV, in one pass, nothing written.**

```python
log = "trial-07.csv"
spec = ss.RecordingSpec(id="trial-07", tables=[ss.Table(
    "t",
    index=ss.IrregularTime(column="time", unit="s", start="2026-12-18T09:00:00Z"),
    columns=[ss.Column("time", "double", unit="s"), ss.Column("x", "double", unit="mm"),
             ss.Column("force", "double", unit="N"), ss.Column("state", "category")],
    parts=[ss.Part(arrays={"time": ss.CsvColumn(log, "Time (s)"), "x": ss.CsvColumn(log, "Position (mm)"),
                           "force": ss.CsvColumn(log, "Force (N)"), "state": ss.CsvColumn(log, "State", dtype="category")})],
)])
with ts.Recording.open(spec) as rec:
    running = (rec["state"] == "RUN").windows()
    print(rec["force"].per_window(running).mean())
spec.checked().save("trial-07.recording.json")     # freeze it, with block checks
```

**3. Hand-written: two HDF5 files, the second starting after a pause.**

```json
{"seriessource": 1, "id": "hours",
 "tables": [{"name": "t",
   "index": {"kind": "regularTime", "start": "2026-12-18T09:00:00Z", "step": "1 ms"},
   "columns": [{"name": "x", "dtype": "double", "unit": "mm"}],
   "parts": [
     {"arrays": {"x": {"kind": "hdf5", "file": {"kind": "path", "path": "hour-09.h5"}, "dataset": "/x"}}},
     {"start": "2026-12-18T10:06:40Z",
      "arrays": {"x": {"kind": "hdf5", "file": {"kind": "path", "path": "hour-10.h5"}, "dataset": "/x"}}}]}]}
```

The first file starts at 09:00:00 and holds an hour; the second starts at
10:06:40, so 400 s between them are a gap. Positions run on (3,600,000 is the
second file's first row) but play no part in time: the second part's own
`start` places it.

**4. Interleaved raw binary.**

```python
arrays = {"x": ss.Raw("dump.bin", dtype="<f4", offset=0, stride=8),
          "y": ss.Raw("dump.bin", dtype="<f4", offset=4, stride=8)}
```

**5. A remote HDF5 file with status codes (limelight's SES recordings).**

```json
{"kind": "hdf5", "file": {"kind": "url", "url": "https://data.example/rec.h5", "sha256": "…64 hex…", "sizeBytes": 2147483648},
 "dataset": "/values", "column": 3}
```

with the table's `parts[0].status` naming `/status` column 3, and the
recording's `statusCodes` saying what its codes mean.

**6. Follow a CSV a logger appends to, from a script run every hour.**

```python
template = ss.RecordingSpecTemplate(
    files=ss.Glob("/data/rig/run.csv"), updates="append", id="rig",
    tables=[ss.Table("t",
        index=ss.RegularTime(start="2026-12-18T09:00:00Z", step="1 ms"),
        columns=[ss.Column("x", "double", unit="mm"), ss.Column("force", "double", unit="N")],
        part=ss.Part(arrays={"x": ss.CsvColumn(ss.FILE, "Position (mm)"),
                             "force": ss.CsvColumn(ss.FILE, "Force (N)")}))],
)
with template.follow(state="hourly-means.state.json") as new:
    if new.from_scratch:
        means.clear()
    with ts.Recording.open(new.spec) as rec:      # only the rows since the last run
        means.append(rec["force"].mean())
    means.save()
```

After two runs, the follower's spec holds one part for the file, its range
and blocks extended:

```json
"parts": [{"rowCount": 7200000,
  "arrays": {"x": {"kind": "csv", "file": {"kind": "path", "path": "/data/rig/run.csv"}, "column": "Position (mm)",
                   "bytes": [33, 162470001],
                   "check": {"kind": "blocks", "blocks": [[33, 0, "5c1d…"], [1478912, 65536, "9e1f…"], "…", [162470001, 56320, "41ac…"]]}},
             "force": {"kind": "csv", "file": {"kind": "path", "path": "/data/rig/run.csv"}, "column": "Force (N)",
                       "bytes": [33, 162470001], "check": {"kind": "blocks", "blocks": ["…the same…"]}}}}]
```

**7. A logger's new files, each starting at its own moment.**

```python
template = ss.RecordingSpecTemplate(
    files=ss.Glob("/data/rig/run-*.csv"), updates="append", drop="oldest", id="rig",
    tables=[ss.Table("t",
        index=ss.IrregularTime(column="time", unit="s", start="1970-01-01T00:00:00Z"),   # the column holds Unix time
        columns=[ss.Column("time", "double", unit="s"), ss.Column("force", "double", unit="N")],
        part=ss.Part(arrays={"time": ss.CsvColumn(ss.FILE, "Unix time (s)"),
                             "force": ss.CsvColumn(ss.FILE, "Force (N)")}))],
)
```

Each row's time is absolute, so files from separate runs place themselves,
and a time that goes backwards between files raises.

**8. A nightly export another tool rewrites.**

```python
template = ss.RecordingSpecTemplate(files=ss.Glob("/exports/daily.csv"), updates="replace", check="file", ...)
with template.follow(state="report/state.json") as new:
    if new.from_scratch:
        report.rebuild(new.spec)      # a rewrite is never given as an increment
```

**9. A broken promise.**

```text
ss.SourceRewrittenError: /data/rig/run.csv is 81 MB, shorter than the 162 MB
already read, but the template says updates="append", which promises files
only grow. To start again: template.follow(state=..., from_scratch=True).
If the file is rewritten on purpose, use updates="replace".
```

**10. A checked spec read after its file was edited.**

```python
spec = ss.RecordingSpec.load("trial-07.recording.json")   # block checks
spec.open().table_of("force")...                           # raises SourceChangedError at the first edited block,
                                                           # before any of its values are given out
```

**11. A limelight project using a spec (section 15).**

```dhall
let SS = ./seriessource-v1.dhall

in  Limelight.Manifest::{
    , datasets = [ SS.RecordingSpec::{ id = "rig", tables = [ ... ] } ]
    , ...
    }
```

```python
project.add_dataset(ss.RecordingSpec.load("trial-07.recording.json"))
fig.line(x="trial-07['time']", y="trial-07['force']")
```

## 15. limelight

Decided 2026-12-18: limelight's sources are replaced by `RecordingSpec`s, its
internals may change completely, and its examples are updated with it.

### 15.1 What changes in the language

| limelight v1 | Becomes |
|---|---|
| `Manifest.sources : List Source` | `datasets : List SS.RecordingSpec` (the name language-v2.md planned) |
| `Source = < csv | hdf >`, `IndexedTableFromCsv`, `IndexedTableFromHdf5` | one `RecordingSpec`: one table, one part, whose arrays are `csv` or `hdf5` |
| `ArraySchema`, `DataType` | a table's `columns`, the same fields |
| `Index` (untagged, prefixed fields) | the tagged index of section 7.2: `timeOrigin` + `EpochOffset` become `start` (a moment, or `"0 <unit>"` for relative), `timeStepNom`/`timeStepDenom`/`timeStepUnit` become `step` (`"1/1000 s"`), `startOrdinal` becomes a period (`"2024-01"`), `*CoordArray` becomes `column` |
| `HdfArrayBinding`, `HdfStatusBinding` | `hdf5` arrays in `arrays` and `status` |
| `StatusCode`, `StatusMeaning`, `StatusMarker` | `statusCodes`, unchanged fields |
| `path` + `local : Optional LocalFile` + `remote : Optional RemoteFile` | `file`: `path` (bundled: inside the package; local: outside it) or `url` |
| `fileFingerprints` (`sha256Prefix8`, never checked) | full `sha256` on the file, or blocks; verified on read |
| `header : Bool` (ignored by the app) | `format.header`, honoured |
| `largeSeriesChunkSize` | a lightspeed reader setting; a `TimeSeriesArtist` may still ask for one |
| `SourceProvenance`, `DocumentSignature` | `provenance`, `signatures` (signing `dataSha256`) |
| `TableViewSpec.data : Text` | a `DataReference` (as language-v2.md plans) |

Bindings (`id['column']`), artists, maps and table views are otherwise
unchanged. `seriessource-v1.dhall` is imported by limelight's language
reference, and `dhall_subset.py` must read it. Packages written by the old
language still open: the reader turns a v1 `Source` into a `RecordingSpec`.

### 15.2 Packages and files

- **Bundled** files are `path`s inside the package; **local** files are `path`s
  outside it, allowed only in a package opened under a `.local` name, never a
  network path, only a regular file, and always with `sha256` and `sizeBytes`
  (limelight's local-path rules, applied by limelight when it reads a spec);
  **remote** files are `url`s. `LL bundle`, saving a figure and writing a
  dataset package call `ss.bundle` (section 12.8): arrays captured in memory
  are written to HDF5 there, and nowhere else; files are copied as they are,
  or referenced for `.local` packages.
- Writing a package rebases relative paths as today.
- Dataset packages (`.llds`, `.lldsf`, `.lldsf.local`) hold one `RecordingSpec`
  and its files; their `contentSha256` and `dataSha256` are the spec's
  (section 7.5). CSV datasets may now be `.lldsf.local` too: a CSV is a file
  like any other.

### 15.3 Reader and writer

- The writer API (`csv_dataset`, `hdf_dataset`, `array`, `hdf_array`, `Index`
  constructors, `EpochOffset`) becomes a thin layer that makes a
  `RecordingSpec`; captured datasets and large-plot HDF5 files are written by
  `RecordingWriter` (section 12), CSV still losslessly.
- `verify` checks every file's digest, every status code, every binding, and
  that a CSV's columns are in its header and parse as their dtypes (none of
  which v1 checks for CSV).
- Downloads, trusted hosts, sign-in and the download cache are unchanged; they
  serve `url` files.
- The large-series bridge disappears into lightspeed's `plot_series(spec, ...)`
  (section 13.2).

### 15.4 Every v1 feature, and where it goes

Every field in limelight-v1-00 to -03 has a place above: `DataType` (5.3),
`ArraySchema` (7.1), every `Index` variant, `TimeOrigin`, `EpochOffset`,
`StepUnit` (`Gs` written as `"1000000000 s"`), calendars and render anchors
(7.2), status codes with markers and
colours and the 30-absent limit (7.1, 7.4), 2-D `column` (5.2), local, remote
and bundled files (5.1, 15.2), provenance and signatures (7.5),
`largeSeriesChunkSize` (13.2). Planned features gained on the way: CSV status
columns, calendar indexes for HDF5 (and any file), the irregular gap
threshold (`gapOver`), piecewise-regular time (parts with indexes), full
digests checked on read, and `header` honoured.

### 15.5 The examples

| Example | Data today | Change |
|---|---|---|
| example00_simple_physicalmeasurements | hand-written Dhall: CSV, `header`, fingerprints, `noIndex` and `regularCalendar` (day), `date`, provenance | rewrite its `project.dhall` to `datasets` with `SS.RecordingSpec`; fingerprints become `sha256` (computed by the build script) |
| example01_lotka_volterra | CSV dataset packages, `irregular_index_array("time")`, a `category` summary table, provenance | none in the scripts if the writer API keeps its names; packages rebuilt |
| example02_signal_filters | CSV, `regular_time(2500 us)` relative, `noIndex` | as 01 |
| example03_story_images | no datasets | none |
| example10_ukhprhp_timeseries | CSV, `irregular_index_array` over integer columns, nullable, descriptions | as 01 |
| example11_ai_stock_prices | CSV, date / natural / text / double, `irregular_index_array("calendar-day")` | as 01 |
| example20_wiki | CSV `noIndex` with `category`; map scatter; `Figure(datasets=[path])` | as 01 |
| example30_largedataset | HDF5 `local_path`, `.lldsf.local`, `regular_time(1 ms)`, 50M points, `ax.series(pkg.source, "y")` | `ax.series` takes the dataset and column; the local file becomes a `path` with `sha256` |
| example31_style_gallery | CSV `irregular_index_array`, `noIndex` with category, `regular_calendar` month | as 01 |
| example40_incremental | HDF5 `local_path`, two 1-D datasets, `regular_time(60 s)`, `ax.series` on two panels | as 30 (its uncommitted one-line change is the owner's, left alone) |
| example90_performance_test | many CSV `noIndex` datasets | as 01 |

`tests/test_examples_build.py` builds every example and must pass, and each
example's report must show the same figures as before (compared with
`mpl_compare`).

## 16. Where it lives, and steps

```text
lightspeed/
  python/          lightspeed-series: depends on seriessource
  seriessource/    seriessource: numpy, filelock; h5py as an extra
    src/seriessource/seriessource-v1.dhall    the Dhall types
  haskell/
  doc/seriessource-format.md                  the JSON forms, specified
```

1. **Level 1, binary:** files, `hdf5` / `npy` / `raw`, checks, JSON and Dhall
   forms with round-trip tests; `ArraySource` and `StatusMap` moved here and
   re-exported by lightspeed, whose tests all pass.
2. **Level 1, CSV:** parsing in place, formats, dtypes, blocks as the row
   index. Tested against numpy reading each column alone, with quoted line
   ends, `\r\n`, a BOM, decimal commas, a units row, and a last record without
   its line end.
3. **Level 2:** tables, columns, every index kind, parts and time, status,
   `open`, `after`, digests, signatures.
4. **Level 3 and following:** templates, `scan`, `updates`, `drop`, `follow`,
   state. Tested with a logger in another process, scanning in random
   increments against one scan at the end.
5. **lightspeed:** `plot_series(spec)`, pyramids keyed by identity, memo
   version 2, the `SourceSpec` wrappers.
6. **limelight:** the language, the reader, the writer layer, packages,
   `verify`, then every example, compared figure by figure.
7. **Writing:** `RecordingWriter` for HDF5, `.npy` and CSV, numbers written to
   read back exactly (property-tested on random float64 and float32 values,
   NaN and infinities, and datetimes to the nanosecond), gzip, rollover and
   `out.template`. Before steps 5 to 7 use it.
8. **timeseries.basis:** `Recording.open(spec)`, segments across parts, its
   files as specs, `save()` through the writer, `large_plots.py`.

## 17. Open questions

1. **Calendar indexes.** Kept (2026-12-18): saying "these are daily readings"
   or "monthly" needs `regularCalendar` / `irregularCalendar`, and
   `calendarPeriod` is the type of an irregular calendar index's column, so
   language-v2.md's question whether to drop it is answered: no. Downstream
   libraries that cannot use them yet raise a clear error. Proposed, not yet
   agreed: an optional `timeZone` (IANA name) saying which zone a day is in,
   needed to place a period on a UTC axis and for `EveryCalendar` rollover;
   and weeks starting on Monday, as ISO weeks do. (`start` written as a period
   is in section 7.2.)
2. **Growing HDF5 files** (written with SWMR) and log rotation by renaming:
   not covered; `"append"` covers CSV and raw files only.
3. **Writer defaults:** no compression (fastest; readable everywhere), or
   gzip level 4 (smaller; reading costs CPU)? And should rounding CSV numbers
   (`decimals=`) be allowed at all, or only exact output?
