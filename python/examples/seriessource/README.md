# lightspeed with seriessource

How lightspeed plots a seriessource `RecordingSpec` (the reference is
`python/README.md`). The examples are the interface: they were written
first, and `tests/test_examples.py` runs every one.

Run each one from `python/`:

```
uv run python examples/seriessource/01_plot_a_recording.py
```

| Script | Shows |
|---|---|
| `01_plot_a_recording.py` | `plot_series(ax, spec, column)` from `from_hdf5` and `from_csv`; which column; the badge |
| `02_x_column.py` | x from the x column: elapsed, UTC, numbers, positions; `axis_kind`; one kind per Axes |
| `03_parts_and_joins.py` | one pyramid per part, each on its own range; parts that run on joined, a pause a break; `gapOver` |
| `04_status.py` | status codes as legend entries and marks; `missing_styles`; what is in the key; an undeclared code |
| `05_calendar.py` | calendar x columns: dates, and with a time zone, UTC |
| `06_cache.py` | pyramids named by key: a moved checked file keeps its pyramid, an unchecked one is rebuilt; the cap |
| `07_files_change.py` | a file edited under a plot: the badge; a missing file raises at once |
| `08_lifetime_and_hook.py` | kept alive by the Axes; `close()`, `with`, the figure closing; the hook |
| `09_without_matplotlib.py` | `RecordingView` frames; `part_pieces`; `SeriesPiece.in_memory` |
| `10_growing_files.py` | a growing template plotted again from `scan(since=)` |

## Decisions

- The version is written in `pyproject.toml`.
- Mask bit 1 is unused: an undeclared status code raises while building. Absent codes take bits 2 onward, in the order
  `statusCodes` lists them.
- `missing_styles` is keyed by status code everywhere: `plot_series`,
  `plot_pieces`, `SeriesPlot` and a view's `missing_styles()`.
- `SeriesPlot.message` is the error's text, or None. On an error the badge is
  made even with `indicator=False`, and names the file by its base name.
- A calendar period's `midpoint` is its first day plus half its length,
  rounded down to a whole day; a time zone's offset is taken at local
  midnight.
- The key holds only what shapes the pyramid (schema 7): the y (and status)
  identities, and, when the pyramid stores coordinates, the x array's
  identity and `xFrom` (how they are made: `ns`, `values`, or `calendar` with
  its renderAnchor). A range of moments or numbers stores none: it is placed
  by its start and step, which are not in the key.
- A break is drawn as one NaN point at the midpoint of the gap; zoomed out,
  the buckets either side of a break are drawn at their own extent, and a
  part of one bucket is widened to a bucket's width so it can be seen.
- One lock per `Recording` serialises its reads.
- On Agg, `plt.close(fig)` does not send `close_event`, so a plot on a
  figure closed that way stays open until `close()`.
- `pyramid_keys(spec, column)` is public, so a caller can see the names.
- `progress` is called only while something is built; a part with no rows has
  no piece.
