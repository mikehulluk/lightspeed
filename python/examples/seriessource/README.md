# lightspeed with seriessource

How lightspeed 0.1 plots a seriessource `RecordingSpec`
(`doc/seriessource.md`, sections 13.2, 13.3 and 16, step 5). They were
written first, as the interface to build to, and `tests/test_examples.py`
runs every one.

Run each one from `python/`:

```
uv run python examples/seriessource/01_plot_a_recording.py
```

| Script | Shows |
|---|---|
| `01_plot_a_recording.py` | `plot_series(ax, spec, column)` from `from_hdf5` and `from_csv`; which column; the badge |
| `02_x_from_the_index.py` | x from the index: elapsed, UTC, numbers, positions; `axis_kind`; one kind per Axes |
| `03_parts_and_joins.py` | one pyramid per part; parts that run on joined, a pause a break; `gapOver` |
| `04_status.py` | status codes as legend entries and marks; `missing_styles`; what is in the key; an undeclared code |
| `05_calendar.py` | calendar indexes: dates, and with a time zone, UTC |
| `06_cache.py` | pyramids named by key: a moved checked file keeps its pyramid, an unchecked one is rebuilt; the cap |
| `07_files_change.py` | a file edited under a plot: the badge; a missing file raises at once |
| `08_lifetime_and_hook.py` | kept alive by the Axes; `close()`, `with`, the figure closing; the hook |
| `09_without_matplotlib.py` | `RecordingView` frames; `SeriesPiece` and `pyramid_in_memory` |
| `10_growing_files.py` | a growing template plotted again from `scan(since=)` |
