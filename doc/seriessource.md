# seriessource: describing source recordings

Status: **proposed** (2026-12-17, revised 2026-12-18 to two levels), not
built. What is decided is marked so; section 10's questions are open. Design before code, as for
[rolling-series.md](rolling-series.md), which this note builds on and does not
replace.

## 1. What it is for

Two libraries read recorded series, and each ties "what is the source" to its
own idea of a file:

| | lightspeed | timeseries.basis |
|---|---|---|
| Names a source by | `SourceSpec`: an HDF5 path, dataset names, `x0` / `dx` | `Recording.open()` on its own HDF5 layout, or `open_dataset()` on an HDF5 dataset plus a `TimeBase` |
| Reads samples through | `ArraySource` (any 1-D array; only `HdfArraySource` exists) | `_Samples`, private: an array in memory, or an HDF5 dataset |
| Knows a source changed by | path, size and modification time, then a hash of the data | the recording's `id`, size and modification time |
| Rolling data | in memory only (rolling-series.md); on disk is section 8, "not now" | not at all: "reading a file that is still being recorded is not supported" |

**seriessource** is a small package, beside lightspeed in this repository, that
says what a recording is and where its samples are, without copying them.
Both libraries take their input from it. Then:

- lightspeed's cache format and timeseries.basis' recording format are
  implementation details: caches and stores of a source, never the source
  itself;
- a new kind of input (CSV, raw binary, another HDF5 layout) is added once, in
  seriessource, not once per library;
- a **rolling recording**, one that is still being written, can be described,
  and read by another process while it grows.

## 2. What it is not

- **Not a plotting or analysis library.** It holds no pyramids, anchors
  arithmetic, windows or statistics. lightspeed draws; timeseries.basis
  calculates.
- **Not the live stream of rolling-series.md.** A `RollingSeries` is samples
  appended in memory, by the process that draws them, 20 times a second.
  seriessource is for recordings kept on disk. The two meet in section 7.3.
- **Not a file format of its own**, except `recording.jsonl` (section 5),
  which is the object model written down, and the stores of converted inputs
  (section 4.4).

## 3. Requirements

1. **Describe without converting.** An existing HDF5 file, raw binary file or
   `.npy` file is described where it is, and read by row range.
2. **Every input reads by row range**, at a cost proportional to the rows.
   An input that cannot (CSV) is converted once, in one pass (requirement 3).
3. **CSV: many columns in one pass.** Loading several columns of one CSV reads
   the file once, not once per column, and gives an array per column.
4. **Rolling.** A recording may still be growing. Rows, once published, never
   change; new rows are added at the end; the oldest may be dropped from the
   start. Nothing ever reads a file, or a part of one, that is still being
   written.
5. **Snapshots.** A reader works on a snapshot: every channel up to a fixed
   end, which does not move under it. A later snapshot sees more.
6. **Says when it changed**, cheaply, so a plot or a cache can tell "same
   rows" from "more rows" without reading them.
7. **Identity.** Every array can say what it is and whether it has changed,
   so caches built from it (pyramids, stored results) can be found again and
   thrown away when stale.
8. **Language neutral.** Every object has a JSON form, specified as
   cache-format.md is, so the Haskell implementation can read them later.
9. **Few dependencies.** numpy, and filelock for locks between processes (as
   lightspeed already uses); h5py for HDF5 inputs, as an extra.
10. **From scratch or incremental.** A source written by another process -
    one CSV it keeps appending to, or log files it rolls over - can be read
    whole, or read for only what is new since the last run. Both give the
    same rows: reading in increments, however they fall, equals reading once
    (section 6).

## 4. The object model

Two levels. Each is useful without the one above it.

1. **Arrays:** how to read rows of one 1-D array, and whether it has changed.
2. **Recordings:** channels, how they are sampled, and where their rows are,
   as rows of level-1 arrays.

### 4.1 Rules for every object

- **One JSON form each.** Every object of both levels has exactly one JSON
  form. `obj.to_json()` gives it and `seriessource.from_json(...)` reads it
  back; the two are inverse, and the tests check the round trip for every
  class. An array inside a recording is written in exactly its level-1 form,
  with no shorter form of its own.
- **Values, not handles.** A `Recording` and its parts never change once made.
  What grows is a **source** (section 6): `source.snapshot()` gives the
  `Recording` it holds now.
- **Paths** in JSON are relative to the folder of the file they are written
  in, so a recording can be moved or copied whole. Absolute paths are allowed.
- **`identity()` is not written.** It describes a file as it is now, so it is
  worked out from the file when read, not stored.
- **An array in memory has no JSON form.** Its values are in no file, so
  `to_json()` raises and says to save it first.
- **Sources have JSON forms too.** A source (section 6), such as `from_csv`
  over `LogFiles` with its columns, times and `updates=`, is written the same
  way; its JSON form names its state folder (section 6.6).

### 4.2 Level 1: arrays

`ArraySource` moves here from lightspeed, unchanged, and gains an identity:

```python
class ArraySource(Protocol):
    length: int
    dtype: np.dtype
    def read_range(self, start: int, end: int) -> np.ndarray: ...
    def iter_blocks(self, block_size: int) -> Iterator[np.ndarray]: ...
    def identity(self) -> ArrayIdentity: ...
    def close(self) -> None: ...
```

One class per kind of storage, each with its JSON form:

| Python | JSON | Notes |
|---|---|---|
| `HdfArray("run.h5", "/x")` | `{"hdf5": {"file": "run.h5", "dataset": "/x"}}` | today's `HdfArraySource`; needs h5py |
| `HdfArray("t.h5", "/values", column=3)` | `{"hdf5": {"file": "t.h5", "dataset": "/values", "column": 3}}` | one column of a 2-D dataset |
| `NpyArray("x.npy")` | `{"npy": {"file": "x.npy"}}` | memory-mapped |
| `RawArray("x.bin", dtype="<f4", offset=0)` | `{"raw": {"file": "x.bin", "dtype": "<f4", "offset": 0}}` | optionally a `stride` for interleaved columns |
| `MemoryArray(values)` | none (section 4.1) | identity from a hash of its content |

They can be used directly, with no recording and no files of seriessource's
own:

```python
x = ss.HdfArray("run.h5", "/x")
x.length                  # 3_600_000
x.read_range(0, 1000)     # the first 1000 values
x.identity()              # ("hdf5", "/data/run.h5::/x", (size, mtime_ns))
```

`ArrayIdentity` is `(kind, location, version)`. Two arrays with equal
identities hold the same values, so a cache built from one (a lightspeed
pyramid, a timeseries.basis stored result) is valid while the identity is
unchanged.

lightspeed keeps `ArraySource` and `HdfArraySource` importable from its own
namespace (re-exported), so nothing that uses them today changes.

### 4.3 Level 2: recordings

```python
ss.Recording(
    channels={
        "x": ss.Channel("continuous", dtype="<f4", unit="mm", sample_times="fast"),
        "state": ss.Channel("categorical", dtype="<i2", labels={0: "REST", 1: "RUN"},
                            sample_times="fast", status=ss.StatusMap([(0, "valid"), (9, "absent")])),
    },
    parts=[
        ss.Part(
            times={"fast": ss.RegularTimes(anchor="2026-12-17T10:00:00Z", first=0, count=5000, spacing_s=0.001)},
            arrays={"x": ss.HdfArray("parts/000001.h5", "/x"), "state": ss.HdfArray("parts/000001.h5", "/state")},
            status={"state": ss.HdfArray("parts/000001.h5", "/state_status")},
        ),
    ],
)
```

```json
{"seriessource": 1, "id": "7f4c...",
 "channels": {
   "x": {"kind": "continuous", "dtype": "<f4", "unit": "mm", "sample_times": "fast"},
   "state": {"kind": "categorical", "dtype": "<i2", "labels": {"0": "REST", "1": "RUN"},
             "sample_times": "fast", "status": [[0, "valid"], [9, "absent"]]}},
 "parts": [
   {"times": {"fast": {"regular": {"anchor": "2026-12-17T10:00:00Z", "first": 0, "count": 5000, "spacing_s": 0.001}}},
    "arrays": {"x": {"hdf5": {"file": "parts/000001.h5", "dataset": "/x"}},
               "state": {"hdf5": {"file": "parts/000001.h5", "dataset": "/state"}}},
    "status": {"state": {"hdf5": {"file": "parts/000001.h5", "dataset": "/state_status"}}}}]}
```

**The recording.** `id` is different for every recording and stays the same
as it grows; caches built from it are recognised by it. `seriessource` is the
version of the JSON forms.

**A channel** has a `kind` (`continuous`, `boolean` or `categorical`), its
stored `dtype`, optionally a `unit` and `description` (plain text), `labels`
for a categorical channel, and a `status` map (valid, skip, absent:
`StatusMap`, moved here from lightspeed, since it says what a sample means;
how lightspeed turns it into mask bits stays in lightspeed). `sample_times`
names the channels sampled together: channels with the same name share their
times in every part.

**A part** holds consecutive rows of its channels: for each channel, a level-1
array (all of its rows, by default, or `{"array": ..., "rows": [start, end]}`
for some of them), and for each `sample_times` name, when its rows are:

- **regular:** `anchor` (a UTC moment), `first`, `count`, `spacing_s`, and
  optionally `start_offset_s`. Row `i` is at
  `anchor + start_offset_s + (i - first) * spacing_s`.
- **irregular:** `anchor`, `first`, `count`, and `offsets_s`: a level-1 array
  of offsets in seconds, one per row.

Every part carries its times whole, so nothing about times is split between
places.

**Rows have an absolute index**, as in rolling-series.md: `first` is the index
of a part's first row, and row `i` of a channel is the same row of every
channel sampled with it. A part that starts after the previous one ended
leaves a **gap**: the rows between are missing, the same rule as
`RollingSeries.append(values, start=idx)`. A part with another anchor or
spacing starts a new run. timeseries.basis makes each unbroken stretch a
segment; lightspeed draws a gap as missing.

**Reading it** gives the pieces of a channel, the shape `SeriesPiece` already
takes (`pieces.py`) and the shape of a segment in timeseries.basis, so neither
library needs a new idea to read it:

```python
for piece in recording.channel("x").pieces():
    piece.index_range           # (first, end): absolute indexes
    piece.array, piece.rows     # a level-1 array, and its rows that hold them
    piece.status                # the matching rows of the status array, or None
    piece.times                 # the part's times, cut to these rows
```

### 4.4 Inputs that cannot be read by range: CSV

A CSV cannot be read by row range, so describing it names the columns wanted,
and the first snapshot converts **all of them in one pass**:

```python
source = seriessource.from_csv(
    "log.csv",
    channels={"x": "Position (mm)", "y": "Force", "state": "State"},
    times=seriessource.TimesFromColumn("Time", unit="s", anchor="2026-12-17T10:00:00Z"),
    # or: times=seriessource.RegularTimes(anchor=..., spacing_s=0.001)
)
```

- The file is read once, in blocks of rows; each block's chosen columns are
  parsed together and appended to one array per column. Memory is one block,
  whatever the file's size.
- The converted columns are a **store**: a recording of its own, with `.npy`
  parts and a `recording.jsonl` (section 5), in the source's state folder
  (section 6.6). Opening the same CSV again with the same columns finds it and
  reads nothing; changing a column or the file converts again. Without a
  state folder (`store=False`), the columns are converted into `MemoryArray`s
  and nothing is written.
- Column types: numbers become float64 (or int64 if every value is an
  integer, as an option), `true` / `false` become Boolean, anything else
  categorical, with its labels. Empty cells are NaN, or an absent status for
  non-numeric channels.
- **A CSV that grows**, or a set of log files, is rolling: each run converts
  only what was added since the last, into a new part of the store. Section 6.
- Sample times from a time column are irregular unless every step is the same
  within a tolerance, in which case they are regular. timeseries.basis decides
  tolerance elsewhere, so the option is the caller's, defaulting to exact.

The same "convert once, in one pass, into a store keyed by the input's
identity" serves any other input that cannot be read by range later
(compressed text, a vendor format).

## 5. The recording file: `recording.jsonl`

A recording kept on disk is one file, beside its data. It is the recording's
JSON form (section 4.3) written one object a line, so that a recording that
grows is only ever appended to:

```text
run/
  recording.jsonl     the recording
  parts/000001.h5 ... its parts, when seriessource wrote them
```

### 5.1 Lines

```json
{"seriessource": 1, "id": "7f4c...", "channels": {"x": {"kind": "continuous", "dtype": "<f4", "unit": "mm", "sample_times": "fast"}}}
{"part": {"times": {"fast": {"regular": {"anchor": "2026-12-17T10:00:00Z", "first": 0, "count": 5000, "spacing_s": 0.001}}}, "arrays": {"x": {"hdf5": {"file": "parts/000001.h5", "dataset": "/x"}}}}}
{"part": {"times": {"fast": {"regular": {"anchor": "2026-12-17T10:00:00Z", "first": 5000, "count": 5000, "spacing_s": 0.001}}}, "arrays": {"x": {"hdf5": {"file": "parts/000002.h5", "dataset": "/x"}}}}}
{"drop_before": {"fast": 5000}}
{"finished": true}
```

- **The first line** is the recording without its parts. It is written once.
- **A part line** is one part's JSON form, written only after the part's
  files are complete and renamed into place, so a listed part can always be
  read.
- **`drop_before`** lets the oldest rows go, as `keep` does for a
  `RollingSeries`. Their files are deleted after the line is written. A
  reader with one open keeps reading it on Linux and macOS; on Windows the
  writer retries later.
- **`finished`** ends it: nothing is appended afterwards.
- A reader takes only lines that end in a newline, so a line being written is
  never half-read.

A finished recording may also be written as one `.json` document, the form of
section 4.3. Both read back to the same `Recording`. An existing folder of
HDF5, `.npy` or raw files is described, where it is and without converting
it, by writing either file; `ss.Recording(...).save("run/recording.json")`
does it from Python.

### 5.2 Writing a rolling recording

```python
with seriessource.RollingWriter("run/", channels=..., part_seconds=5) as writer:
    writer.append({"x": xs, "state": states}, start=index)   # a batch, as RollingSeries.append
```

It buffers each batch and writes a part when `part_seconds` of rows have
arrived (or on `flush()` and on close): to a temporary name, renamed, then
listed. A reader sees new rows once their part is listed, so `part_seconds`
is the delay between writing and seeing. The writer is one process; several
writers to one recording are not supported.

## 6. From scratch or incremental

### 6.1 What a source promises: `updates=`

Every source says, when it is opened, how it may change. It is the caller's
promise, and it is checked: a source that breaks it raises, rather than being
read some other way without saying so.

| `updates=` | Meaning | When it changes | Use for |
|---|---|---|---|
| `"none"` (default) | It never changes | Reading it again raises `SourceChangedError` | A finished file: a trial, an export |
| `"append"` | Rows are only added at the end (and, for logs, old files may be deleted) | Only the new rows are read: **incremental** | A CSV a logger appends to; a logger's new files; a rolling recording |
| `"replace"` | It may change in any way | It is read again whole: **from scratch** | A file regenerated by another tool, such as a nightly export |

- With `"append"`, a change that is not an append (a file that is shorter,
  whose start changed, or that went missing without being dropped) raises
  `SourceRewrittenError`, naming the file and what changed. Nothing already
  built from it is touched. The caller then either reads from scratch on
  purpose (`changes(since=None)`) or, if the source really is rewritten from
  time to time, opens it with `"replace"`.
- With `"replace"`, every change is a reload, even if the new file happens to
  start with the old one: incremental reading is only ever done on a promise.
- What a change gives back says which it was: `changes.kind` is
  `"unchanged"`, `"appended"`, or `"from_scratch"`. `"from_scratch"` comes
  from the first read (no cursor), from `since=None`, and from every change of
  a `"replace"` source. A caller that keeps its own output must rebuild it on
  `"from_scratch"` and may append on `"appended"`.
- The promise is stored with the cursor. Reading with a cursor made under
  another promise raises, so changing `"replace"` to `"append"` starts from
  scratch once, explicitly.

### 6.2 Snapshots

```python
snapshot = source.snapshot()        # a Recording: these parts, these rows
snapshot.version                    # (recording id, parts listed, drop point)
source.changed_since(snapshot)      # cheap: the size of recording.jsonl, or of the files
```

A snapshot never changes, so a calculation or a plot on it is repeatable. A
rolling view takes a new snapshot when `changed_since` says so; the parts it
had are the same arrays with the same identities, so their caches are reused
and only the new parts are read.

### 6.3 Logs written by another process

The case this is for: a process, not ours, that writes a log while it runs.

```python
logs = seriessource.LogFiles("logs/run-*.csv")      # rolled over: many files
logs = seriessource.LogFiles("logs/run.csv")        # or one file, appended to
source = seriessource.from_csv(logs, channels={"x": "Position (mm)", "y": "Force"}, times=...,
                                   updates="append")
```

`LogFiles` is the input: an ordered set of text files, each only ever
appended to, read as one stream of lines. The CSV reader of section 4.4 reads
that stream, every chosen column in one pass, as for a single file. Each
file's header line is checked against the first file's and skipped.

**What counts as written.** Only complete lines: up to the last newline in
each file. A line still being written is read on the next run. Nothing else
needs to be finished, so a single CSV that is never closed works.

**Two shapes of log**, the ones loggers here produce (2026-12-17):

| Shape | Example | What is new on a run |
|---|---|---|
| One CSV, appended to | `run.csv` | the lines after the offset last read |
| New files, one after another | `run-0001.csv`, `run-0002.csv`, ... | the lines added to the newest file read, and every file not seen before |

Files are known by their **name**. Rows run on from one file to the next,
in name order; a number in a name is compared as a number, so `run-10.csv`
comes after `run-9.csv`. A file may keep growing after a newer one appears.

To notice a file that was replaced rather than appended to, the cursor also
keeps a hash of each file's **first 4 KB** (or all of it, if shorter) and its
size. A file whose start no longer matches, or that is shorter than the
offset read, breaks the promise (section 6.1).

Not handled, and raising `SourceRewrittenError` if met: a logger that renames its
file as it rolls over (`run.csv` to `run.csv.1`), one that copies and then
empties it (logrotate's `copytruncate`), and compressed old files. These can
be added later by recognising a file by its first bytes instead of its name.

### 6.4 The cursor

What has been read is a **cursor**: for each file, its name, the byte
offset after the last line read, the rows that gave, and the hash of its
start and its size; and for the whole
input, the next row index. It is a small JSON file, kept by whoever reads -
a converter, lightspeed's cache, a timeseries.basis workspace - never beside
the logs, which are never written to. By default the CSV store keeps it with
the converted parts.

```python
changes = source.changes(since=cursor)         # since=None: from scratch
changes.added      # per channel: new pieces, in order (index range, array, rows)
changes.dropped    # per channel: index ranges that are gone (files deleted by the logger)
changes.kind       # "unchanged", "appended" or "from_scratch" (section 6.1)
changes.cursor     # where the next run starts
```

- **From scratch** is `since=None`: everything is added. There is one code
  path, so incremental runs and one full read give the same rows. The tests
  check this: read a growing input in random increments, and compare with one
  read at the end.
- **Incremental** reads only bytes after each file's offset, and files not
  yet seen. Its cost is the new data, not the whole log.
- **A broken promise** raises (section 6.1): it never gives rows that do not
  match the files.
- **Dropped:** a logger that deletes its oldest files. Rows already read stay
  in whatever the caller made from them; the change only says they are gone
  from the source.

### 6.5 Writing what changed

The CSV store uses this itself: each run converts `changes.added` into a new
immutable part, appends it to its `recording.jsonl`, then saves the cursor. A
reader of the store (section 5) sees a rolling recording, so lightspeed and
timeseries.basis follow a growing CSV exactly as they follow any other.

Any other writer does the same:

```python
changes = source.changes(since=Cursor.load(path))   # Cursor.load gives None if there is none
output.append(changes.added)
changes.cursor.save(path)            # only after the append succeeded
```

The cursor is saved after the append, so a crash between them appends the
same rows again on the next run. Each piece carries its absolute index range,
so a writer that records the last index it holds skips rows it already has.
`RollingWriter.append(start=...)` does.

Many small runs make many small parts. Joining parts into larger ones, which
changes no row and no index, is left for later (section 10).

### 6.6 The state folder: `.seriessource/<fingerprint>`

Everything seriessource keeps between runs lives in one folder per source,
named by a fingerprint of the source's JSON form, so the caller names no
paths:

```text
.seriessource/
  3f9a0c.../                    one source, by fingerprint
    source.json                 the source's JSON form, for people and for ss.states()
    store/                      converted columns (CSV): parts/ and recording.jsonl
    store.cursor.json           how far the store has read the input
    cursors/
      peaks.json                one per follower, by name
      live-plot.json
    locks/
      store.lock                held while converting
      cursor-peaks.lock         held while "peaks" is following
```

- **The fingerprint** is BLAKE2b (16 bytes, hex) of the source's JSON form
  (section 4.1), written canonically: the input's absolute paths or
  pattern, the columns chosen, the sample times, `updates=`, and the version
  of the JSON forms. The same source from any script finds the same folder;
  changing a column or a promise gives a new one.
- **Where:** the `state_dir=` argument, else `$SERIESSOURCE_DIR`, else the
  user's cache folder (`~/.cache/seriessource` on Linux, `$XDG_CACHE_HOME` if
  set, `%LOCALAPPDATA%` on Windows), as lightspeed finds its cache. Decided
  2026-12-17. Not beside the logs by default: their folder may be read-only, and
  the logger's to own. A project can point `$SERIESSOURCE_DIR` at its own
  `.seriessource/` to keep state with the project.
- **Two kinds of state, kept apart.** The **store** is shared: it is
  determined by the source and its input, so any script can use it and
  all get the same rows. A **cursor** belongs to one follower: two scripts
  that each turn new rows into their own output must each have their own
  position, so a cursor is named (`"peaks"`) and the name is required.
- `ss.states()` lists the folders with their sources, sizes and last
  use; `ss.forget(source)` removes one. Nothing is removed otherwise.

### 6.7 Several processes

Each thing written has one rule. Readers never take a lock.

| Written | By | How several processes are kept apart |
|---|---|---|
| The input (logs) | the logger, not us | never written by seriessource; its promise is `updates=` |
| A part file | the one holding the store lock | written under a temporary name and renamed: readers see all of it or none |
| The store's `recording.jsonl` | the one holding the store lock | appended whole lines only; readers take only lines that end in a newline |
| The store's cursor | the one holding the store lock | written to a temporary file and renamed |
| A follower's cursor | the one holding that cursor's lock | as above, and checked against the version it was read at |

**Converting (the store).** Any process that wants new rows takes
`store.lock`, reads the store's cursor again (another process may have just
converted), converts what is still new, writes the parts, appends them to
its `recording.jsonl`, saves the cursor, and lets go. A second process waits and then
finds nothing, or less, to do. Two scripts on one log therefore convert each
row once, and see the same rows.

**Following (a named cursor).** Following takes the cursor's lock for the
whole of "read the changes, write my output, save my position":

```python
with rig.follow("peaks") as changes:     # takes cursors/peaks; waits if another process has it
    if changes.kind == "from_scratch":
        peaks.clear()
    for piece in changes.added["force"]:
        peaks.extend(find_peaks(piece.read(), first_index=piece.index_range[0]))
    peaks.save()
# here, and only if the block did not raise, the cursor is saved
```

- A second process following `"peaks"` waits, or with `wait=False` raises
  `CursorBusyError`, naming the process that has it. Two followers with
  different names run side by side.
- If the block raises, the cursor is not saved: the same rows come next time.
- **Lost updates are checked, not only locked against.** A cursor holds a
  version number; saving it checks that the file still has the version it was
  read at, and raises `CursorConflictError` otherwise. This catches a script
  that used `changes(since=...)` and `save()` by hand, outside `follow()`, and
  file systems where locks do not work (below).
- **`updates="replace"` reloads without disturbing readers.** A reload writes
  a new generation of the store (`store/gen-<n>/`) and then switches to it in
  one rename. A process still reading the old generation keeps its open
  files. Old generations are removed by the next process holding the store
  lock, once no lock file says they are in use; on Windows, a file still open
  is skipped and removed later.

**Locks** are the kind lightspeed takes (cache-format.md, section 7):
`flock` on POSIX, `msvcrt.locking` on Windows, through the `filelock`
package. A lock is let go when its process ends, so a crashed script does not
block others.

**Not handled:**

- **Network file systems** (NFS, SMB) may not honour `flock` between machines.
  The version check on cursors still catches a lost update there, but two
  machines could both convert the same rows into the store. Keep the state
  folder on a local disk, or have one machine convert.
- **Two loggers writing one CSV** cannot be told apart from one logger: the
  lines are read as they are.

## 7. How the two libraries use it

### 7.1 timeseries.basis

- `Recording.open(path)` accepts a seriessource recording (`recording.json`
  or `.jsonl`, or a CSV via `from_csv`) and builds its `Channel`s from a
  snapshot: each unbroken stretch
  of a run is a segment, its `TimeBase` from the run's anchor and offsets.
- Its own recording format becomes one way seriessource can find rows: a
  reader for "a timeseries.basis HDF5 file", so existing files still open.
  Whether `save()` keeps writing that layout, or writes a `recording.json` and one
  part, is open (section 10).
- "Nothing lazy" is unaffected: operations run at once on the snapshot. "No
  reading files mid-recording" still holds: only listed parts are read.
- Segments spanning several parts need a `_Samples` that reads across
  arrays. That is the one new piece of work on that side.
- A workspace result is keyed on the array identities of its inputs, which
  seriessource now gives for every input, not only recordings.

### 7.2 lightspeed, finished data

- `build_or_get_cache` accepts any `ArraySource` (with its identity), not only
  a `SourceSpec`. The memo is keyed on the identity, not on
  `path::dataset`. `SourceSpec` stays, as one way of naming an HDF5 array.
- Each part's array gets its own pyramid. A snapshot's pieces become
  `SeriesPiece`s, so a recording of many parts is drawn as one series today,
  with no format change.

### 7.3 lightspeed, rolling data on disk

Two ways, and both use what exists or is proposed:

1. **Per part**, as 7.2: listed parts are finished, so they get ordinary
   cached pyramids, and a new snapshot adds pieces. Simple, and enough for
   minutes to hours of parts. A day of 5-second parts is 17,000 pieces, and
   `PiecewiseView` queries each piece in view, so zoomed far out this needs
   pieces combined: a pyramid over the parts' top levels (rolling-series.md
   section 8, "on disk", cache schema 4).
2. **Followed into a `RollingSeries`**: a reader that, on each change, appends
   the new parts' rows to a `RollingSeries` (`append(values, start=first)`).
   Memory only, history limited by `keep`, as rolling-series.md designs; the
   same drawing, so a live plot of a recording looks like a live plot of a
   stream.

Neither needs a change to `RollingSeries`. The "on disk" item of
rolling-series.md section 8 becomes: the samples on disk are seriessource
parts, and only the pyramid over them is lightspeed's.

## 8. Where it lives

```text
lightspeed/
  python/          lightspeed-series (import lightspeed): depends on seriessource
  seriessource/    seriessource (import seriessource): numpy; h5py as an extra
    pyproject.toml, src/seriessource/, tests/
  haskell/
  doc/seriessource-format.md   the JSON forms and recording.jsonl, specified (from sections 4 and 5)
```

Released on its own, tagged `seriessource-v*`, as the Python and Haskell
packages are tagged `python-v*` and `haskell-v*`. timeseries.basis depends on
seriessource directly, and on lightspeed only for plots, as now.

## 9. Steps

1. **Arrays:** move `ArraySource`, `HdfArraySource` and `StatusMap` to
   seriessource, with identities; lightspeed re-exports them. No behaviour
   change; all of lightspeed's tests pass.
2. **Recordings:** `Recording`, `Channel`, `Part`, the times; `.npy` and raw
   arrays; JSON forms with round-trip tests for every class; `recording.json`
   and `recording.jsonl` read and written.
3. **CSV in one pass:** `from_csv`, stores keyed by identity. Tested against
   reading each column on its own with numpy, on files with empty cells,
   quoted fields, and a last line without a newline.
4. **Logs, from scratch or incremental:** `LogFiles`, cursors,
   `changes(since=...)`. Tested with a logger in another process that appends
   to one CSV, and one that starts new files, against one full read; and that
   a replaced or shortened file raises under `updates="append"` and reloads
   under `updates="replace"`.
5. **Rolling recordings:** appending to `recording.jsonl`, `RollingWriter`, `drop_before`,
   `changed_since`. Tested with a writer and a reader in separate processes.
6. **lightspeed:** `build_or_get_cache` from any `ArraySource`; snapshots as
   `SeriesPiece`s.
7. **timeseries.basis:** `Recording.open` on a seriessource recording; segments across
   parts; its own format as a reader.

## 10. Open questions

1. **Delay for rolling recordings:** settled (2026-12-17), not a concern.
   It arises only for recordings written by `RollingWriter`, whose rows a
   reader sees once their part is written, `part_seconds` later. Logs from
   another process have none: every complete line is read when a reader asks.
2. **Who writes rolling recordings:** settled (2026-12-17). Other programs,
   writing a CSV they append to or new files (section 6.3). `RollingWriter`
   stays, for recordings written from Python.
3. **Part files.** HDF5 (one file a part, every channel in it; needs h5py) or
   `.npy` (one file per channel per part; numpy only, many more files)?
   Proposed: HDF5 by default, either readable.
4. **timeseries.basis' `save()`:** keep its own layout, or write a
   `recording.json` and one part, so there is one format?
5. **CSV sample times:** a time column, regular times given by the caller, or
   both? And is "regular if every step is equal" right, or should the caller
   always say?
6. **Dropping old rows on disk:** should a rolling recording ever delete its
   oldest parts, or is `drop_before` only for disk-limited loggers?
7. **Joining small parts.** Incremental runs every few seconds make many small
   parts. Join them into larger ones in the background, or leave it to the
   caller?
