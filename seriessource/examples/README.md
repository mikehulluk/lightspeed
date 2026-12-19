# seriessource examples

The examples are the interface: each level's were written first, and the
tests run every one. Each script makes its own small files in a temporary
folder and prints what it reads. They are grouped by level: `l1/` for single arrays (level 1), `l2/`
for recordings (level 2), `l3/` for templates (level 3), `l4/` for writing.
Run them from `seriessource/`:

```
uv run python examples/l1/01_binary_files.py
uv run --with h5py python examples/l1/02_hdf5.py
uv run --with h5py --with Pillow python examples/l1/08_two_d_arrays.py
```

## `l1/`: arrays

| Script | Shows |
|---|---|
| `01_binary_files.py` | `.npy` and raw binary files: interleaved records, byte order, a range of rows |
| `02_hdf5.py` | HDF5: a dataset, a column of a 2-D dataset, a field of a compound one, strings (needs h5py) |
| `03_csv_columns.py` | CSV columns as text or parsed as a type; empty cells; errors that name the line |
| `04_csv_formats.py` | `;` and decimal commas, skipped lines, a units row, a BOM, latin-1, no header, `NA` |
| `05_checks.py` | `checked()`: appends are fine, edits raise; identity follows content, not location |
| `06_json.py` | saving specs as JSON with relative paths, and reading them back |
| `07_numpy_arrays.py` | from numpy arrays in memory to specs: `np.save`, a structured array as raw columns, a memory map |
| `08_two_d_arrays.py` | `ss.Array2D` from `.npy`, HDF5, raw and image files (PNG, TIFF; one channel, `channel=`); `read(rows=, columns=)`; Fortran order, steps and multi-page TIFFs refused; checks of 65,536 values (needs h5py and Pillow) |

## `l2/`: recordings

`l2/` shows level 2 (doc section 7): recordings made of tables, columns and
parts. Written first as the interface to build to; each now runs.

| Example | Shows |
|---|---|
| `01_from_files.py` | `ss.from_hdf5`, `from_npy`, `from_raw`; opening, `PartReader`s, `part.x` |
| `02_csv.py` | `ss.from_csv` with a stored x column, categories, status; `renamed`; one pass per file |
| `03_by_hand.py` | `RecordingSpec`, `Table`, `Column`, `Part`, the x column and `ss.Range`; two rates; joins |
| `04_status_and_categories.py` | status codes and what they mean; category labels |
| `05_check_save_identity.py` | `checked`, `save`, `load`, `data_sha256`, `content_sha256` |
| `06_after.py` | only the rows added since a previous spec |
| `07_calendar.py` | monthly and daily readings, `time_zone` on the calendar column |
| `08_own_rate_per_block.py` | each block on its own measured rate: a range per part; `gap_over` |
| `09_not_time_series.py` | a spectrum, a depth profile, rows only, elapsed time, numbers counted from a moment |
| `10_images.py` | a recording's `images`: a map from `.npy`, a microscope's PNG, a spectrogram from HDF5 (a `datetime` range across, frequency edges up), `ss.axis_kind`, `out.image`, reading back, refusals (needs h5py and Pillow) |

## `l3/`: templates

`l3/` shows level 3 (doc sections 8, 9 and 11): a rule that makes a
recording from files that come and go.

| Example | Shows |
|---|---|
| `01_folder_of_trials.py` | `RecordingSpecTemplate`, `Glob`, `TableTemplate`, `ss.FILE`; `scan()`; files in number order |
| `02_follow_a_growing_csv.py` | `follow(state=)`: only new rows each run; state saved only on success |
| `03_rolling_files.py` | new files each hour, oldest deleted: `drop="oldest"`, `RowsLostError` |
| `04_paired_files.py` | `ss.FilePattern("{dir}/{stem}.status.csv")`: a status file beside each data file |
| `05_broken_promises.py` | `updates="none"` and `"append"` broken; `from_scratch=True` |
| `06_replaced_export.py` | `updates="replace"`: a rewritten export starts the follower again |
| `07_save_and_identity.py` | saving and loading a template; `templateSha256` |

## `l4/`: writing

`l4/` shows `RecordingWriter` (doc section 12): arrays from memory
written to files that read back exactly, with the checked spec that reads
them.

| Example | Shows |
|---|---|
| `01_write_hdf5.py` | `RecordingWriter`, `out.table`, `out.write`, `out.spec`; the spec inside the file; `ss.load("run.h5")`; a failed writer leaves no file |
| `02_write_csv.py` | `ss.CsvOptions`: `;`, decimal commas, a units row; the `.ssrec` beside the CSV; empty text and no value |
| `03_exact_values.py` | float64, NaN and infinities read back exactly; naive date-times and unsaid `nullable` refused |
| `04_status_and_categories.py` | `status=` columns and codes; categories written as labels or codes |
| `05_rollover.py` | `rollover=ss.Every("1 h")`, `name=`, `out.template`, following the files; a writer started again |
| `06_parts_from_files.py` | `parts_from_files=True`: a template over files that hold their own spec; `drop="oldest"` |
| `07_tables_and_gzip.py` | two tables in one HDF5 file; `ss.Hdf5Options(compression="gzip")` keeps the checks |
