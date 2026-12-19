# The lightspeed cache format

This is the contract between the Python and Haskell implementations. A cache
directory written by one must be read, extended and shared by the other, while
both are running. It describes **schema version 6**, what the Python package
writes as of `lightspeed-series` 0.1.0.

Anything here that the Python code does differently is a bug in one or the
other; fix the code or this document, never leave them apart. A change to what
is written bumps `schema_version` (section 3.1) and is made in both
implementations together.

The words *must*, *must not* and *should* are used in their usual
specification sense.

## 1. What is cached

A **series** is one column of one part of a seriessource `RecordingSpec`
(doc/seriessource.md, section 13.2): `N` rows, read through seriessource
from whatever files the spec names (the **source**):

- **y**: the column's values, read as its column type. A number or boolean
  type (a category is its codes).
- **x** (optional): for an *irregular* series, a coordinate per row (section
  1.1). It must be non-decreasing; a build that finds a row less than the one
  before it fails. A *uniform* series has no x: row `i` is at coordinate `i`.
- **status** (optional): an integer code per row, with the spec's
  `statusCodes` saying what each code means (section 5).

The cache never stores the axis mapping (`x = x0 + coord * dx`): it holds
coordinates (or row numbers), so the part's place on the axis can change
without a rebuild.

### 1.1 Coordinates

How the x column of the column's table (doc/seriessource.md, section 7.2)
gives x, for one part: the x column's array in that part is a **range**
(`start + n × step`, nothing stored) or **stored** in a file.

| x column, in this part | Series | x stored |
|---|---|---|
| none (the table has no x) | uniform | none |
| a range of `datetime`s or numbers | uniform | none |
| stored numbers (`double`, `integer`, `natural`) | irregular | the column's values, in their own type |
| stored `datetime`s | irregular | nanoseconds since 1970, UTC, as 64-bit integers |
| `date` or `calendarPeriod`, a range or stored | irregular | the day its `renderAnchor` names, as days since 1970-01-01, 64-bit integers |

For a calendar column, the `midpoint` anchor is the period's first day plus
half its length in days, rounded down to a whole day.

A cache holds a **pyramid** of levels. Level 0 has one bucket per
`chunk_size` consecutive samples; each level above has one bucket per two of
the level below. Every bucket records the min and max of the values it covers,
which kinds of missing sample it covers, and, for an irregular series, the min
and max coordinate it covers.

## 2. The cache directory

One directory holds the caches of any number of series, and is shared by any
number of processes, in either language, at once.

```
<cache dir>/
  <key>.h5                   one cache file per series (section 3)
  locks/
    build-<16 hex>.lock      taken to build one series' cache (section 7)
  cache-*.h5.tmp             a cache file being written (section 3.4)
```

There is no index of the files: a series' file is found by working out its
key (section 4) and opening `<key>.h5`.

Where the directory is, when the caller does not say, is up to each
implementation; Python's default is in its README. Two implementations share
a cache only if they are pointed at the same directory.

The directory is capped, by default at 10 GB of `*.h5` files (Python:
`lightspeed.cache_limit()`). Opening a cache file sets its modification time
to now. Once a view of a series has opened its parts' cache files, building
any that were not there, it removes the `*.h5` files with the oldest
modification times, never one the view uses, until the files fit: once per
view, not once per file built. A file another process has open may fail to
be removed on Windows; it is skipped.

## 3. The cache file

`<key>.h5`, an HDF5 file. The name is the series' key (section 4), 32
lower-case hex digits, and `.h5`.

### 3.1 Root attributes

| Attribute | HDF5 type | Value |
|---|---|---|
| `schema_version` | 64-bit signed integer | `6` |
| `key` | variable-length string | the key; must equal the file name's stem |
| `source_length` | 64-bit signed integer | `N`, the number of samples |
| `chunk_size` | 64-bit signed integer | samples per level-0 bucket; a power of two |
| `irregular_x` | 8-bit unsigned integer | `1` for an irregular series, `0` for a uniform one |
| `dtype` | variable-length string | the type y is read as, as a numpy dtype string (below) |
| `x_dtype` | variable-length string | the type x is stored as (section 1.1), likewise; present only when `irregular_x` is 1 |
| `level_starts` | 1-D array of 64-bit signed integers | `n_levels + 1` numbers: level `L`'s buckets are rows `level_starts[L]` up to `level_starts[L + 1]` of the datasets below. Starts at 0; there is at least one level |
| `source_path_hint` | variable-length string | the y file's name (or URL) when the cache was built. Informative only |
| `dataset_path_hint` | variable-length string | which table, part and column, as `table 't', part 0, column 'force'`. Informative only |
| `built_at` | variable-length string | when the cache was built, ISO 8601 with a UTC offset (`2026-11-15T21:24:43.622841+00:00`). Informative only |

Strings are UTF-8. A reader must not depend on the three informative
attributes.

The dtype strings are numpy's `str(dtype)`: a native little-endian type is
its name (`float64`, `float32`, `int64`, `int32`, `int16`, `int8`, `uint64`,
`uint32`, `uint16`, `uint8`), and a big-endian one is its type code
(`>f8`, `>f4`, `>i8`, `>i4`, `>i2`, `>u8`, `>u4`, `>u2`). They describe the
source, not the cache file's own datasets, whose types are fixed below.

### 3.2 Levels

Every level's buckets are in one dataset, level 0 first, then level 1, and
so on (`level_starts` says where each begins), so that a reader opens a
small pyramid in one read, or two with x:

| Dataset | Element type | Present |
|---|---|---|
| `/buckets` | compound: `y_min` 64-bit IEEE float, `y_max` 64-bit IEEE float, `missing` 32-bit unsigned integer | always |
| `/x` | compound: `x_min`, `x_max`, each the x dataset's element type (as `x_dtype`) | irregular series only |

Both are 1-D, `level_starts[n_levels]` long. Byte order is the writer's
(HDF5 records it, and readers convert). Each dataset is chunked, with a
chunk shape the writer chooses, and compressed with the **LZF** filter (HDF5
filter id 32000) - see section 8, issue 1.

A reader must treat the file as corrupt (and so rebuild it, section 7) if
the `key` attribute does not match the file name, if `schema_version` is
not one it reads, if an attribute or dataset is missing, or if a dataset is
not as long as `level_starts` says. Other errors opening the file (it is not
there: a miss; no permission, too many files open: an error, raised, never
a rebuild) are not the file's.

A reader may keep levels in memory and read others from the file as needed
(Python reads every level of at most 2^20 buckets, and level 0's x always,
and closes the file; it keeps at most 16 files open for larger levels).

### 3.3 Bucket contents

**Level 0.** Bucket `b` covers samples `b * chunk_size` up to (not including)
`min((b + 1) * chunk_size, N)`; the last bucket is shorter when `N` is not a
multiple of `chunk_size`. So `B_0 = ceil(N / chunk_size)`, and `0` for an
empty series.

For each bucket, over the samples it covers, with each sample's *value* and
*kind* as section 5 gives them:

- `y_min`, `y_max`: the least and greatest value as a 64-bit float, ignoring
  samples whose value is NaN. A bucket with no non-NaN value has NaN for both.
- `missing`: the bitwise OR of the samples' kind bits (section 5).
- `x_min`, `x_max` (irregular): the least and greatest coordinate, in the x
  dataset's own type. Since x is sorted, the first and last.

**Levels above 0.** Level `L + 1` pairs the buckets of level `L` from the
start: bucket `j` combines buckets `2j` and `2j + 1` of level `L`. When `B_L`
is odd, the last bucket of level `L` is carried up unchanged as the last
bucket of level `L + 1`. Combining:

- `y_min` is the lesser of the two ignoring NaN (`fmin`): NaN only if both
  are NaN. `y_max` likewise with the greater (`fmax`).
- `missing` is the bitwise OR.
- `x_min` is the lesser, `x_max` the greater.

So bucket `j` of level `L` covers samples from `j * chunk_size * 2^L` (and to
the end of the series for the last bucket).

**How many levels.** Level 0 is always present, even when empty. A level
`L + 1` is made from level `L` while `B_L > 1` and `B_L > 8`; the first level
with 8 buckets or fewer is the top. (8 is `MIN_LEVEL_BUCKETS`.)

### 3.4 Writing

A cache file is written to a temporary file in the cache directory, named
`cache-<random>.h5.tmp`, closed, and then renamed over `<key>.h5` in
one atomic step. A reader therefore sees a whole file or none. A writer must
remove its temporary file if it fails.

If the rename fails because another process has the destination open (Windows
refuses to replace an open file) and the destination exists, the writer
removes its temporary file and uses the existing one: it has the same key,
so the same contents.

## 4. The key

The cache file is named by a key worked out from the spec alone, never by
opening a file: so finding a series' cache is computing its key and opening
`<key>.h5`. It names what the series holds, through seriessource's array
identities (doc/seriessource.md, section 7.5), and how it is reduced:

- a **checked** array's identity is its block checks and how it is read,
  never its path, so a checked file that is moved or copied keeps its cache;
- an **unchecked** local file's identity includes its path, size and
  modification time, so a file that is touched or replaced gets a new cache.

The key is the first 32 hex digits of seriessource's `digest` (SHA-256 of
canonical JSON, doc/seriessource.md) of this object:

```json
{
  "lightspeedCache": 6,
  "chunkSize": 512,
  "y": "<identity of the y array, read as the column's type>",
  "x": "<identity of the x column's array in the part, read as its type> | null",
  "xFrom": {"from": "values | ns | calendar", ...} | null,
  "status": "<identity of the status array, read as integer> | null",
  "statusMap": "<the status map's fingerprint (section 5.2)> | null"
}
```

- `x` and `xFrom` are null for a uniform series (section 1.1): its place
  on the axis (a range's start and step) is not in the key. Otherwise `x` is
  the x array's identity (for a calendar range, the range's identity:
  doc/seriessource.md, section 7.5, so its first period, step and row count)
  and `xFrom` holds only what else shapes the stored coordinates, so that
  what only places them (a `timeZone`, `gapOver`, the column's name or
  unit) shares a cache:
  - `{"from": "values"}`: a stored number column's values;
  - `{"from": "ns"}`: stored date-times as nanoseconds;
  - `{"from": "calendar", "renderAnchor": a}` for a `date` or
    `calendarPeriod` column, with `"unit": u` too for stored dates when the
    anchor is not `periodStart` (where a period ends depends on its kind; a
    range's identity already holds its kind).
  `renderAnchor` is `periodStart` when the spec leaves it out.
- `status` and `statusMap` are null for a series with no status array.

Before reading, an implementation checks each array it opens has the
identity its key was made from, and fails if not: the file changed between
working out the key and opening it.

## 5. Sample kinds and the missing mask

Each sample has a **kind**, which says whether it is drawn:

- **valid**: drawn at its value.
- **skip**: not a sample at all (a sensor read every tenth tick has nine
  skipped ticks in ten). Not drawn; the line joins across it, unmarked.
- **missing, of some kind**: a sample was expected and there is none, or it
  is NaN. Not drawn; the line breaks there, and the gap can be marked.

Each kind of missing is one bit of the 32-bit `missing` mask:

| Bit | Kind |
|---|---|
| 0 | NaN: a NaN value whose status is valid, or any NaN in a series with no status |
| 1 | unused (schema 3's "unknown"): a status code the spec does not declare fails the build |
| 2-31 | the codes the spec's `statusCodes` say mean *absent*, in the order they are listed: the first such code is bit 2, the next bit 3 |

A valid or skipped sample contributes no bits.

### 5.1 Values

With no status array, a sample's value is y converted to a 64-bit float, and
its kind is NaN-missing if that value is NaN (only a float type can be) and
valid otherwise.

With a status array, a sample's kind is its code's (a code the spec does
not declare is an error; a valid code over a NaN value is NaN-missing), and its value
is y converted to a 64-bit float where the kind is valid and NaN otherwise.
So a skipped or missing sample never affects `y_min` or `y_max`.

### 5.2 The status map

The spec's `statusCodes`, as a list of `(code, meaning)` pairs, meaning one
of `valid`, `skip`, `absent`; labels, markers and colours are only drawn, and
are not part of it. No code may be declared twice, and at most 30 may be
`absent`.

Each code gets a number: `-1` for valid, `-2` for skip, and its bit for
absent (2 for the first absent code declared, and so on). The
**fingerprint** names the whole map:

1. Sort the codes in ascending numeric order.
2. Write each as `<code>:<number>` in decimal (`0:-1`, `2:2`, `-5:-2`) and
   join them with `,`.
3. SHA-256 of that ASCII text; the first 16 lower-case hex digits.

So the map `[(0, valid), (1, skip), (2, absent)]` is `0:-1,1:-2,2:2`.

## 6. Locks

Each lock is an exclusive lock on a file under `locks/`, created if it is
not there, of the kind Python's `filelock` package takes: `flock(fd,
LOCK_EX)` on POSIX, and a C-runtime byte-range lock (`msvcrt.locking`) on
Windows. An implementation must take the same kind, so the two exclude each
other; on Windows that needs checking against `filelock` itself. The lock
files are never removed.

- `build-<16 hex>.lock`: held while building one series' cache. The hex is
  the first 16 digits of its key.

A process that does not find a series' cache file takes its build lock, then
looks for the file again - another process may have just built it - and
builds only if it is still not there. A process that finds the lock held
waits for it.

## 7. Reading (informative)

Not part of the file format, but what each implementation does with it, so
that both draw a series the same way.

To show coordinates `[c0, c1]` with about `T` buckets:

1. Find the sample range `[i0, i1)` that covers it. Uniform: `i0 = floor(c0)`,
   `i1 = ceil(c1) + 1`. Irregular: binary-search level 0's `x_max` for `c0`
   and `x_min` for `c1` to find the chunks, then the raw x of just the first
   and last chunk for the exact samples. Clamp to `[0, N)`.
2. With `w = (i1 - i0) / T`: if `w >= chunk_size`, read level
   `L = min(floor(log2(w)) - log2(chunk_size), n_levels - 1)`, buckets
   `floor(i0 / (chunk_size * 2^L))` up to `ceil(i1 / (chunk_size * 2^L))`.
   Otherwise read the source itself: the raw samples if there are at most `T`,
   or else buckets of `ceil((i1 - i0) / T)` samples reduced as level 0 is.
3. Place each bucket at the midpoint of its first and last sample's
   coordinate: of its `x_min` and `x_max` (irregular), or of its first and
   last row (uniform), spanning from the one to the other.
4. Leave out every bucket whose `y_min` is NaN and whose `missing` is 0: it
   holds only skipped samples, and the line joins across it.

A cache file is only ever replaced whole (section 3.4), so a reader may keep
one open while another process writes a new cache for the same source.

## 8. Open issues

Things in schema version 6 that work for Python alone and get in the way of a
second implementation. Each is a candidate for a later schema version. (Schema 3's
issues of the content hash - chunk size, block size and element type not in
it - went with it: the key holds all three.)

1. **LZF compression.** LZF is h5py's own filter, not part of the HDF5
   library: a reader in any other language needs the LZF filter plugin
   installed to read a cache at all. DEFLATE (gzip, filter id 1), with the
   shuffle filter, is built into every HDF5 and would remove the dependency,
   at some cost in build time.
2. **Numpy dtype strings.** `dtype` and `x_dtype` are numpy's spellings, so
   other readers need a table to parse them (section 3.1). Plainer would be
   to drop them and read the type from the HDF5 datasets themselves, or to
   spell them out (`float`, `little`, `64`).
3. **Integers wider than 53 bits** lose precision in `y_min` and `y_max`,
   which are 64-bit floats whatever the source type.
4. **Growing files** (planned): live data appended to a source while it is
   drawn. Whole-file caches named by key assume a source that does not
   change; extending a pyramid as rows arrive will need a cache that can be
   appended to, and the key will need to allow for it.
5. **The key needs seriessource.** Working it out takes seriessource's array
   identities and canonical JSON, so a second implementation needs those too
   (or seriessource's own rules for them).
