# seriessource: the decisions in force

Why some rules of [seriessource.md](seriessource.md) are as they are, where
that is not plain from the rule. Only rules still in force are here; the
reference says what each rule is. lightspeed's and pfig's own decisions are
in [python/examples/seriessource/README.md](../python/examples/seriessource/README.md)
and [pfig/doc/pfig-format.md](../pfig/doc/pfig-format.md).

## Principles

- **It works, or it explodes when it might be wrong.** Anything that might
  give other values without saying so raises: a file that changed, a type
  that would be guessed, a name in two places, a key no rule reads.
- **One way to do each thing.** One reader verb (`read`), one way to say
  evenly spaced x (`step=` and `start=`), one JSON reader and one writer,
  one word for a directory ("folder"), one namespace for downloads
  (`ss.downloads`).
- **No backward compatibility.** An interface may break; projects pin the
  version they were written for.
- **Examples first.** Each level's examples were written as its interface
  before it was built, and the tests run them: where the reference and an
  example differ, the example is right.

## JSON and Python

- **No floats in a spec.** A number that is not a whole one is text
  (`"0.001"`), read exactly as a fraction, so a spec's canonical JSON (RFC
  8785) and its hashes are the same in every language. pfig documents hold
  finite floats; the one writer (`ss.write_json`) writes a whole one as an
  integer so that one number is one form.
- **`null` is never a value**: a field is given or left out, so there is one
  form for "not given".
- **Integers within ±(2^53 − 1)**, which every JSON reader holds exactly.
- **Python fields that name a thing are positional, the rest keyword-only**
  (`ss.Column("force", "double", unit="N")`): a call never depends on the
  order of optional fields.
- **Paths are relative to their document**, always, so a folder of files and
  specs can be moved whole. Confinement (`confine=True`, `"checked"`) is how
  a package refuses a path that leaves it.
- **Each saved document has its own extension** (`.ssrec`, `.sstemplate`,
  `.ssfollow`), so a GUI's open dialog offers the right files, and
  `ss.load` and `ss.load_template` each refuse the other's.
- **Saving refuses an existing file** unless `overwrite=True`: replacing a
  data file silently invalidates every spec checked against it.

## Errors

- **What a spec says that cannot be** is a `SpecError`, when it is made or
  loaded; **what files turn out to hold** is a `SourceChangedError`, when
  read; **a call made wrongly** (an option, a type) is `ValueError` or
  `TypeError`; an existing target is `FileExistsError`. The writer and the
  spec raise the same class for the same rule.

## Arrays and checks

- **Checks are blocks of 65,536 rows** (or values), each hashed as the
  values' little-endian bytes, so compression, chunking and byte order never
  change a check, and a moved checked file keeps its identity. A CSV's
  blocks are also its row index.
- **An unchecked file is known by its stat** (size, times), so any change
  raises; a checked file is verified block by block as it is read, never
  hashed whole again.
- **An empty line in a CSV raises**, even in a one-column file: a stray
  blank line would silently add a row.
- **Digits are ASCII** in every type; types are never guessed (a column says
  its `dtype`; helpers read no values).
- **Columns give float64 and int64**, whatever width is stored, so values do
  not depend on the file's storage.

## Recordings

- **A table's x is one of its columns** (or none), so data that is not a
  time series, and blocks each at their own rate, are tables like any
  other. A range is only ever an x column's array.
- **A bare-number step needs a declared x column**: `step=0.001` alone could
  be seconds or anything else.
- **The added x column is named after its step**: the period for calendar
  steps (`day`, `month`...), else `time`.
- **Parts may not overlap**, range after range strictly; a table without x
  joins every part to the one before.
- **Status codes need labels**, and colours and markers are names every
  library draws (`ss.is_color`), so a file valid here draws the same
  everywhere.
- **Identity**: `dataSha256` holds what the values are (tables sorted by
  name, each array's identity, exact ranges), never labels, units or file
  locations; `contentSha256` is the spec as saved without file locations,
  and is what signatures sign.
- **Tables and columns are found by name** (`spec.tables["t"]`,
  `spec.table_of("force")`), never by position.

## Templates, following and downloads

- **A glob matching nothing raises**; files are taken in one order.
- **`updates` is one field** (`"none"`, `"append"`, `"replace"`), and under
  `"replace"` growth counts as replaced.
- **A follower's state is a spec** (`.ssfollow`), under a lock with a
  version, so two processes never both save.
- **seriessource fetches every `url` file** (a GUI keeps only its windows):
  `ss.downloads.fetch` refuses only blocked hosts, so a consent dialog can
  download from an undecided one; reading in `"never"` mode raises
  `NotDownloaded`, so a GUI never blocks.
- **A bundle is of local files or of downloads, never both**, and names its
  copies after its document.

## Two-dimensional arrays

- **A 2-D array is its own small thing** (`Array2D`, a recording's
  `images`); tables do not change. An N-D design (a `rowShape` on every
  array) was set aside as too complex: an image would go through parts,
  joins, templates and following.
- **Axes are named by storage** (`rowAxis`, `columnAxis`), so data stored
  with time down its rows is drawn in place; `datetime` axes are allowed so
  a spectrogram shares a UTC axis with a recording's tables.
- **One layout, C order**: a Fortran-order `.npy` is refused (a raw file in
  Fortran order is the C-order array of the reversed shape).
- **An image file's check is of its decoded values**, so the same pixels
  saved again verify; a JPEG decoded differently by another version fails
  its check rather than give other values.
- **An HDF5 dataset must be exactly 2-D**; a cap of 16,777,216 cells for
  drawing, with no pyramid.
