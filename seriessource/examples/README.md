# seriessource examples

Each script makes its own small files in a temporary folder and prints what
it reads. They are grouped by level: `l1/` for single arrays (level 1).
Run them from `seriessource/`:

```
uv run python examples/l1/01_binary_files.py
uv run --with h5py python examples/l1/02_hdf5.py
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

Level 1 is the part built so far. Recordings (level 2, `l2/`), templates
and following (level 3, `l3/`), and the writer come with later steps of
`doc/seriessource.md`, section 16.

## Level 2: recordings (planned interface)

`l2/` shows the planned level-2 interface (doc section 7), written before it
is built so it can be reviewed. These do not run yet; `tests/test_examples.py`
skips them until `ss.RecordingSpec` exists.

| Example | Shows |
|---|---|
| `01_from_files.py` | `ss.from_hdf5`, `from_npy`, `from_raw`; opening, `PartReader`s, `part.index` |
| `02_csv.py` | `ss.from_csv` with a time column, categories, status; `renamed`; one pass per file |
| `03_by_hand.py` | `RecordingSpec`, `Table`, `Column`, `Part`; two rates, parts with `start_row` and `start` |
| `04_status_and_categories.py` | status codes and what they mean; category labels |
| `05_check_save_identity.py` | `checked`, `save`, `load`, `identity` (dataSha256), `content_sha256` |
| `06_after.py` | only the rows added since a previous spec |
| `07_calendar.py` | monthly and daily readings, `time_zone` |
