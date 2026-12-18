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
