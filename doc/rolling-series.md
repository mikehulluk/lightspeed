# Rolling series: design

Status: **proposed, needs further review** (2026-11-15), not built. Nothing
here is agreed yet, and section 9's questions are open. Design before code:
this says what a rolling series is for, what it must do, and how it fits what
lightspeed already has, so the code can follow once it is agreed.

## 1. What it is for

Today lightspeed draws a series that is finished: a file that does not change,
reduced once into a cached pyramid. A **rolling series** is one that is still
arriving - samples appended a few at a time, many times a second, while it is
drawn, with the oldest let go once there is more than the history kept.

The first user is BigO's Aperture live plot (`bin/aperture-live-plot.py`): a
node's sensors, streamed through Aperture's data port and drawn scrolling, one
axis per sensor. What it needs sets the first version (rates and plots as
the user expects them to grow, 2026-11-15, not only as the script is today):

| | Aperture live plot |
|---|---|
| Rate | 0.5 to 1000 rows a second, one value per live sensor per row (50 today) |
| Arrival | in batches, every few hundred ms (the node's reads, then the network) |
| History kept | 1 hour, whatever is shown |
| History shown | 10 s to 1 h, chosen from a drop-down |
| Size | at most 1 h x 1000 Hz = 3.6 million samples a sensor: memory, not disk |
| x | the row index on the stream's grid: `t0 + (idx - i0) / step * dt` - uniform |
| Missing rows | a jump in the index (lines Aperture dropped, reads that failed) |
| Redraw | 20 times a second, the right edge moving continuously (a playout delay) |
| Plots | several at once, on different timebases (section 4.4) |

As of 2026-11-15 the script does this itself: a `Trace` of numpy arrays
concatenated each tick, and a min/max per pixel column on a grid fixed in
absolute time (so a peak keeps its column as the trace scrolls), with a NaN
where the index jumps. That works at 50 Hz - about 4 ms a sensor to draw a full
hour - but not at 1000 Hz. Measured on 2026-11-15 (on a loaded machine, so
perhaps high by up to 2x):

| An hour at 1000 Hz, one sensor | the script's way |
|---|---|
| memory, (t, v) as float64 | 58 MB |
| each tick's append (concatenate the hour) | 4 ms, 20 times a second |
| each redraw of the whole hour (min/max over every sample) | 47 ms, against 50 ms for everything |

A redraw that reads every sample in the window cannot keep up with one sensor,
let alone several plots of several. At 1000 Hz the pyramid is not an
optimisation: it is what makes a redraw cost the pixels, not the samples.

## 2. Why in lightspeed, not in each app

What the script had to get right is what lightspeed already decides for a
finished series, and a second live plot would have to get it right again:

- **buckets on a fixed grid**, not counted from the window's edge, so scrolling
  does not make peaks flicker (the script's first version did: with five
  minutes shown, one point in six changed from one redraw to the next with no
  new data);
- **one bucket per pixel column**, and the raw line once there are fewer
  samples than columns;
- **missing samples shown**, as a gap and a mark, not joined over;
- **the same look** as a finished series in limelight: the same band, the same
  marks, from the same `Frame`.

And what lightspeed lacks for it is the same thing its own planned "rolling"
item needs (cache-format.md, section 9, issue 7). One design serves both.

## 3. Requirements

1. **Append** a batch of samples - values, and optionally status codes - in
   index order. Cost: proportional to the batch, not to the history.
2. **Keep** at most a given number of samples (or seconds), dropping the oldest
   whole buckets; the grid does not move when the start is dropped.
3. **Gaps**: an append that starts beyond the next expected index leaves the
   samples between missing, drawn as a gap and counted as missing samples.
4. **Query** an x range at about T buckets, as `query_range` does today,
   returning a `QueryResult`; and so a `Frame`, through `SeriesView`. Cost:
   proportional to T, not to the samples in the range.
5. **Stable**: a bucket that no append has touched gives the same min and max
   from one query to the next. Only the newest bucket of each level changes as
   samples arrive.
6. **Says when it changed**, so `SeriesView.frame` can tell "same view, new
   data" (draw) from "same view, same data" (nothing to do).
7. **No new dependencies**: numpy only. No HDF5, no files, no cache directory
   in the first version.
8. **Rate**: up to 1000 samples a second a series, with an hour kept, and an
   append, a query and the memory all bounded as in section 4.5.
9. **Several plots, several timebases** (section 4.4): any number of views of
   one series at once, each with its own window, width and redraw rate, sharing
   the series' data; and series of different rates on one axis.

Not in the first version (section 8): an irregular x, a series that survives a
restart (on disk), more than one writer at a time.

## 4. Design

### 4.1 The series

```python
series = RollingSeries(x0=t0, dx=dt, keep=3600 * 1000, chunk_size=64)
series.append(values, start=idx)        # idx: the index of values[0]
series.append(values)                   # start defaults to the next index
series.version                          # bumped by every append and trim
```

It holds, in memory:

- **the raw samples** of the history kept, in a ring buffer (values as float64,
  NaN for missing, and the missing-kind bits per sample when there are status
  codes), addressed by absolute sample index; at 1000 Hz an hour is 29 MB a
  sensor (section 4.5, and open question 5);
- **the pyramid**: level 0 has one bucket per `chunk_size` samples, level L one
  per `chunk_size * 2^L`, each bucket min, max and missing mask, exactly as a
  cache file's levels (cache-format.md, section 3.3), but as ring buffers;
- `first` and `end`, the absolute indexes of the oldest sample kept and of one
  past the newest.

Buckets are on the **absolute index grid**: bucket `b` of level L covers indexes
`b * chunk_size * 2^L` onwards, whatever has been trimmed. That is what makes
requirement 5 hold, and it is the same grid a finished series uses.

**Append.** The new samples go into the raw ring. Level 0's buckets they touch
are recomputed from the raw samples (all but the last are complete); each level
above recomputes only the buckets whose children changed - for a small batch,
one or two per level. Levels are added as the series grows, as `cascade_levels`
would make them (while a level has more than 8 buckets).

**Gaps.** An append whose `start` is beyond `end` first fills the indexes
between as missing samples, of kind NAN_KIND (bit 0): the same as a NaN in a
finished series, so a gap draws as one and is marked as one. (Whether a dropped
row deserves a kind of its own is open: section 9.)

**Trim.** When more than `keep` samples are held, whole level-0 buckets are
dropped from the start, and the buckets of each level wholly before the new
`first`; a level's first bucket may then be partial, holding only the samples
kept.

### 4.2 Querying it: one query, two kinds of source

`query_range` reads only a handful of things from a `CacheHandle`: the series'
length, `chunk_size`, `n_levels`, whether x is irregular, slices of a level's
`y_min` / `y_max` / `missing` (and `x_min` / `x_max`), and the raw samples
(through the `SourceSpec`). So the change is to name that as a protocol,
`LevelSource`, which both kinds of source implement:

| | `CacheHandle` (a finished series) | `RollingSeries` |
|---|---|---|
| sample indexes | `0` to `source_length` | `first` to `end` |
| a level's buckets | slices of HDF5 datasets | slices of the level's ring |
| raw samples | read from the source file | read from the raw ring |
| changes | never | every append (`version`) |

and `query_range` (with `full_x_range` and the raw fallback) is written against
`LevelSource` instead of `CacheHandle` and `SourceSpec`. The one real change in
the query is that a series need not start at index 0: the range is clamped to
`[first, end)` rather than `[0, source_length)`. The level choice, the bucket
arithmetic, skipping buckets of only skipped samples, and the raw fallback stay
as they are, so both kinds of series are queried, and drawn, the same way.

`SeriesView` takes a `LevelSource`, and keys "nothing to draw" on the view
**and** the source's `version`: `frame(...)` returns None only if neither the
view nor the data has changed since the last frame.

### 4.3 Drawing

Unchanged: a `Frame`, drawn by `lightspeed.mpl` or by the app. An app that
scrolls - Aperture's playout delay, its "seconds ago" axis - keeps doing that
itself, and asks for the window `[now - delay - shown, now - delay]` each
redraw; the right edge is the app's business, not the series'.

### 4.4 Several plots, several timebases

"Timebase" covers three things, and the design handles each the same way: the
series holds samples by index, and every view maps its own x range onto them.

1. **One series in several plots, with different windows** - the last 10 s in
   one, the last hour in another, a frozen range a user has zoomed into in a
   third. One `RollingSeries`, one `SeriesView` per plot. The pyramid serves
   any window from the same data, each view at its own level (10 s at 1000 Hz
   across 850 columns reads raw samples; an hour reads level 6), so there is
   no copy per plot. Each view remembers what it last drew; one append bumps
   `version`, and each view redraws when it next asks.
2. **Series of different rates on one axis** - a 1000 Hz sensor beside a
   10 Hz one. Each series has its own `x0` / `dx`, so both are queried in the
   axis' units (seconds), each at its own level; each grid is fixed for its own
   series, so neither flickers.
3. **Different x axes for the same samples** - seconds ago (scrolling), clock
   time, sample index. The series stays in one unit (its `x0` / `dx`, say host
   seconds); the axis is the view's business: "seconds ago" is the app
   subtracting the right edge, as the script does now.

Plots in separate processes each read Aperture's data port (it serves any
number of readers) and keep their own series; nothing is shared between
processes in the first version.

What it does not do: put two **clocks** on one axis. Two nodes' streams are
each anchored at their first row's arrival, so their x is host time, but
lining them up closer than the arrival jitter needs a common clock from the
nodes (open question 6).

### 4.5 Cost

T is the buckets a view asks for, about its width in pixels.

| | today's script | rolling series |
|---|---|---|
| append, per batch | concatenate the whole history | the batch, plus about one bucket per level |
| draw, per view | every sample in the window (47 ms for an hour at 1000 Hz) | between T and 2T buckets from one level, whatever the window |
| draw, zoomed in past level 0 | - | at most `chunk_size` x T raw samples (64 x 850 = 54,000) |
| memory, an hour at 1000 Hz | 58 MB, (t, v) | 29 MB values (+ 14 MB bits, if status codes) + about 2 MB of levels (at `chunk_size` 64) |

So a redraw costs about the same for 10 s as for an hour, and for 50 Hz as for
1000 Hz; ten views of five series at 20 redraws a second is ten thousand small
reads a second, not ten thousand passes over an hour. `chunk_size` bounds the
worst case (a window just wider than raw): 64 is a reasonable start at
1000 Hz, smaller for slow series.

## 5. What Aperture's script becomes

`Trace` and `minmax_downsample` go; per live sensor, a `RollingSeries` with
`x0` / `dx` from the stream's anchor and spacing and `keep` an hour of rows;
each data-port row is an `append` at its `idx` (a jump in `idx` is the gap,
for free); each redraw asks a `SeriesView` for the window's `Frame` and draws
it. The script keeps its threads, its control port, its playout delay and its
y range.

It draws a band and edges, as limelight does, instead of today's zig-zag line
through each column's min and max - or the zig-zag, from the same `Frame`
(open: section 9).

## 6. Steps

Steps 2 and 3 end with a benchmark that gates the next: 1000 Hz, an hour kept,
eight series, four views each at 20 redraws a second, appends in 50 ms batches
- on one core, well inside the time between redraws.

1. `LevelSource`: write `query_range`, `full_x_range` and the raw fallback
   against it; `CacheHandle` + `SourceSpec` implement it. No behaviour change:
   every existing test passes, and limelight's.
2. `RollingSeries`: append, gaps, trim, version; tests that it gives the same
   buckets as a finished series built from the same samples (requirement 5,
   checked against `cascade_levels`), and that untouched buckets do not change.
3. `SeriesView` on a `LevelSource`, keyed on `version`.
4. A release of lightspeed-series.
5. Aperture's live plot on it (in BigO).

## 7. How it relates to the cache format

Not at all, in the first version: a rolling series is memory only, and writes
no cache file. Its levels are built by the same rules as a cache file's
(cache-format.md, section 3.3), so a rolling series and the finished series it
becomes give the same picture.

## 8. Not now

- **Irregular x** (a time per sample, not an index): Aperture's rows are on a
  grid. When wanted, the raw ring holds x too, and levels keep x_min / x_max.
- **On disk**: a rolling series that is also written down, to survive a
  restart or to be read by another process - an appendable cache file, and so
  a schema version 4 (cache-format.md, section 9, issue 7).
- **Several writers**: one thread appends; queries are from the same thread
  (Aperture's GUI thread does both).
- **Haskell**: on hold.

## 9. Open questions

1. **A dropped row's kind.** NAN_KIND (bit 0) draws and marks it like a NaN.
   A kind of its own ("no data received") would let a plot say why it is
   missing - but bits 0 and 1 are fixed, and the rest are a status map's.
2. **Band or zig-zag** for Aperture: the band matches limelight; the zig-zag is
   what the script draws today. The `Frame` serves both.
3. **Status codes** for a live stream: Aperture sends none today. The design
   allows them (the bits per sample); worth building only when a stream has them.
4. **`keep` in samples or seconds**: samples is exact; seconds is what a user
   chooses. Seconds, converted with `dx`, is probably the friendlier API.
5. **Memory at 1000 Hz**: an hour of raw float64 is 29 MB a sensor. Two ways
   to halve or better: store float32 (exact for sensor values of up to 24
   bits), or keep raw samples for less time than the levels (say the last
   10 minutes raw, the hour as levels: older data zooms in only to level 0,
   64 samples a bucket). Which depends on how many sensors run at 1000 Hz.
6. **Two nodes on one axis**: aligned only as well as their rows' arrival
   times, unless the nodes share a clock. Is that needed, and if so does the
   stream carry the node's time?
7. **The data port at 1000 Hz** (Aperture, not lightspeed): one JSON line a
   row is 1000 lines a second per reader, parsed in Python. Probably fine, but
   worth measuring before the rest; rows batched into one line would make it
   cheap.

## 10. Review (2026-11-16)

An independent read of this note against the code: lightspeed at `8e84ed6`
(`python/src/lightspeed/`), BigO's `bin/aperture-live-plot.py` and Aperture's
data port (`src/hsk/src/BigO/Aperture/Ports.hs`, `Core.hs`) on
`feat/easy-ux`. No code was changed. Line numbers are as of today.

The design holds up: the absolute grid, the pyramid levels and the
`LevelSource` split are right, and the cost claims mostly check out. The
findings that matter most are about the parts the note says "stay as they
are": the raw fallback is not on a fixed grid (finding 1), and section 5
misreads the stream's `idx` (finding 2).

### 10.1 Findings, most important first

1. **The raw fallback flickers, and Aperture's short windows use it.**
   *What:* when the bucket the view needs is narrower than `chunk_size`,
   `_raw_fallback` reduces the raw samples into buckets
   `ceil(sample_count / target_buckets)` wide, counted from `i0`, the window's
   left edge (`query.py:170`, `:178-179`). That is the "counted from the
   window's edge" grid that section 2 says lightspeed avoids. As the window
   scrolls, `i0` moves, so every bucket's samples change from one redraw to the
   next. The width itself also moves by one sample as `i1 - i0` changes
   (`query.py:208-209` uses floor and ceil).
   *Where it bites:* at 1000 Hz across about 850 columns, 10 s needs 11.8
   samples a bucket and 30 s needs 35, both below 64, so both take this path.
   At 50 Hz, 300 s (17.6) and smaller windows do. So does a finished series
   panned in limelight.
   *Change:* put the fallback's buckets on the absolute grid too. Use a
   power-of-two width below `chunk_size` (a level "below 0":
   `2^floor(log2(width))`), start the buckets at `floor(i0 / w) * w`, and only
   then reduce. Measured: reducing 54,000 samples takes 0.14 ms, so this costs
   nothing that matters. This change belongs in step 1, because it changes
   finished series too. Add a test that scrolls the window by fractions of a
   sample and checks that the buckets wholly inside the window do not change.

2. **The stream's `idx` is not a row number.** Section 5 says each row is
   "an `append` at its `idx`".
   *Evidence:* the script turns `idx` into time as
   `(idx - i0) / row_step * row_dt` (`aperture-live-plot.py:461`).
   `row_step` is the node's decimation, and it is only learned from the second
   row (`:454-455`). If a gap comes before the second row, the step is learned
   wrong. `stream-start` gives `dt_ms` (`Core.hs:832`, computed from
   `period_us * decimate`) but not the step itself.
   *Change:* the series index should be the row number,
   `(idx - i0) / step`. Ask Aperture to put `decimate` (the step) into
   `stream-start`, so the script does not have to guess it. Each
   `stream-start`, and each `relaunched`, starts a new index and a new anchor
   (`:387-391`). So the script needs a new `RollingSeries` for each, or a
   `reset(x0=…)`. Say which in the note.

3. **Append per tick, not per row.** At 1000 Hz, one `append` per row per
   sensor is thousands of Python calls a second, each touching about 14 levels
   (a scalar update of 14 levels measured about 6 us; the real one, with
   slicing and missing masks, will be several times that).
   *Change:* section 5 should gather each tick's rows into one array per sensor
   and make one `append(values, start=row)`. Put the rule "a batch per
   append" in the API's docstring and in the benchmark (step 6 already uses
   50 ms batches).
   *Null values:* a null in `v` means either a sensor that was not asked for
   or a value that was not sent (`Core.hs:836`, "null for a value not sent").
   The script leaves both out (`:395-397`). For a live sensor, the batch should
   carry a NaN for that row. That draws it as a missing sample rather than
   needing a gap in the index.

4. **Section 4.2's list is short; the protocol needs these too.**
   `query_range`, `full_x_range` and `sample_index_range_for_x` also use:
   - `spec.x_of_coord` / `spec.coord_of_x`: `x0`/`dx`
     (`query.py:97,100,162,164,175,179,192,208-215`);
   - the status path: `spec.open_y`, `open_status`, `bits_and_values` (which
     applies the `StatusMap`) and `open_x`, opened and closed on every raw query
     (`:133-157`);
   - `SKIP` as well as the missing bits: `not_skipped` (`:145`) and
     `_skipped_buckets` (NaN with a zero mask, `:44-46`);
   - for irregular series, `handle._memo["level0_x_bounds"]`, cached forever on
     the assumption that the handle never changes (`:249-260`);
   - the h5py habit of clamping a slice that runs past the end.

   The query does not use `dtype`, `x_dtype`, `content_hash` or `path`.
   *Change:* the raw read should give back what the query uses, not the file's
   raw form: `read_raw(i0, i1) -> (values float64 NaN where not valid, bits,
   not_skipped, x | None)`. For a `CacheHandle`, that is today's
   `bits_and_values` path. For a rolling series, it is what was stored at
   append time. A level read can return the existing `pyramid.LevelArrays`
   (`pyramid.py:31-41`) for buckets `b0..b1`, already clipped to the buckets
   held and **copied**, not views of the ring (see finding 9). The protocol is
   then: `chunk_size`, `n_levels`, `irregular_x`, `index_range` (first, end),
   `level(L, b0, b1)`, `read_raw`, `x_of_coord`, `coord_of_x` and `version`.
   `RollingSeries` sets `irregular_x = False` and never reaches the memo.

5. **A partial first bucket needs its own rules.** After a trim, each level
   above 0 starts with a bucket that only some of its samples remain in
   (section 4.1). A finished series never has one: its only short bucket is
   the last (cache-format.md 3.3).
   - *The query copes:* `bucket_id0 = i0 // bucket_width` (`query.py:86`)
     gives that bucket once `i0` is clamped to `first`, provided the level read
     maps absolute bucket ids into the ring.
   - *Its x is off:* the point is drawn at the centre of the whole bucket
     (`:99`), which can be before `first`. The newest bucket has the same
     problem at the right end; its centre can be ahead of the newest sample.
     Both are less than a bucket, about one pixel at the chosen level, so this
     is cosmetic. A fix: place an edge bucket at the middle of the samples it
     holds.
   - *Requirement 5 needs a change:* if a trim recomputes the partial bucket
     (as "holding only the samples kept" says), then the **oldest** bucket of
     each level changes as well as the newest. Say so in requirement 5.
     Recompute it from its children (O(levels)), not from raw samples: at level
     13 one bucket is 524k samples.
   - *Step 2's test, as written, cannot pass:* a finished series built "from
     the same samples" (index `first` onwards) is on a grid starting at
     `first`, not at 0. Test against a numpy reference on the absolute grid
     instead, or against a finished series of `[0, end)` with the trimmed part
     NaN. Then compare only the buckets wholly inside `[first, end)`, plus the
     partial one against a direct reduction of the samples kept.

6. **The level choice moves even when no bucket does.** The level comes from
   the clamped sample count (`query.py:66-80`).
   - While the hour is still filling, the "1 h" view's count grows with the
     data, so the level steps up at each doubling. The picture's resolution
     changes under the user, which is not what requirement 5 intends.
   - Where `count / T` sits near `64 * 2^k`, the ±1 from floor/ceil can flip
     the level from one redraw to the next. That is rare for Aperture's
     windows, but possible on a window resize.
   - The cap `min(level, n_levels - 1)` (`:80`) depends on how many levels
     exist, which in the rolling design changes as the series grows.

   *Change:* pick the level from the **unclamped** window,
   `(x_end - x_start) / dx` samples, so a fixed-width window keeps its level
   whatever is held. Consider some hysteresis. Fix `n_levels` when the series
   is made, from `keep`, as `cascade_levels` would give for `keep` samples.
   Then the rings can be allocated once at their full size, levels are never
   added or removed, and the question "kept or removed when trimmed?" goes
   away. A finished series and a full rolling one then have the same
   `n_levels` for the same length.

7. **The float semantics match, if the code is shared.**
   `reduce_block_to_buckets` uses nanmin/nanmax with warnings silenced
   (`pyramid.py:19-28`). `cascade_levels` uses `fmin`/`fmax`, ORs the masks,
   and carries an odd last bucket up (`:196-220`). On the absolute grid, the
   parent of `b` is `2b` and `2b+1` either way, so the results are the same.
   *Change:* write `RollingSeries` with these same functions, not new ones.
   Without status codes, do not store per-sample bits: `nan_bits(values)`
   (`pyramid.py:44-49`) gives NAN_KIND for a gap's NaNs, and the raw fallback
   already does exactly that (`query.py:147`). With status codes, store the
   kind (`int8`, as `sample_kinds` makes, `status.py:92`) rather than
   `uint32` bits. That is 1 byte a sample instead of 4, keeps SKIP, which bits
   cannot, and cuts the "14 MB" of section 4.5 to 3.6 MB. `RollingSeries`
   then also needs the `StatusMap` when it is made.

8. **Keep the public API: add to it, do not change it.** `query_range(handle,
   spec, ...)`, `full_x_range(handle, spec)`, `SeriesView(handle, spec)` and
   `ZoomSync(ax, handle, spec)` are exported (`__init__.py:27-29`) and used by
   limelight.
   *Change:* step 1 adds a `CachedSeries(handle, spec)` adapter that
   implements `LevelSource`. Keep the old signatures as thin wrappers, or make
   `spec` optional when the first argument is a `LevelSource`. Name the
   protocol the way `ArraySource` is named (`arraysource.py:11`, a
   `runtime_checkable` Protocol). On naming: the package says
   `source_length`, `chunk_size`, `n_levels`; the note's `first`/`end` read
   well, so expose them as `index_range` beside `chunk_size`/`n_levels`.

9. **Frames must not alias the rings.** Today every level read is
   `np.asarray(h5 dataset[...])`, a fresh copy (`query.py:90-92`). A ring
   slice is a view, so the next `append` would change a `QueryResult` that
   should be frozen (`query.py:16`), and with it the data matplotlib still
   holds for a pending `draw_idle`.
   *Change:* the level read copies (the arrays are about T long, so this is
   cheap), and a wrap-around slice is concatenated.

10. **Versions and redraws: what `version` buys depends on the plot.**
    - *A scrolling view:* `SeriesView` keys on `(x_start, x_end, buckets)`
      (`view.py:447,467-468`). Adding `version` is right. But a view that
      scrolls asks for a new window every redraw anyway, so it is never a hit.
      `version` only saves work for frozen or zoomed views and for paused
      streams.
    - *`ZoomSync`:* it redraws only on `xlim_changed` (`mpl.py:351-357`), so
      new data on a frozen view never draws. If `ZoomSync` is to serve a live
      series, it needs a `refresh()` that the app calls each tick (it would
      return None when the version is unchanged).
    - *Trims:* say whether a trim alone (which happens only with an append)
      bumps `version`. It should.

11. **Threads: true as stated, but say what the guarantee is.** The script's
    reader thread only parses lines into a queue (`aperture-live-plot.py:291-297`,
    `json.loads` at `:134`). All appends and draws happen in the GUI tick
    (`:370-438`). So "one thread appends and queries" holds. (Section 8 says
    it is "Aperture's GUI thread", but it is the script's.) State in the API
    that `RollingSeries` is not thread-safe, and that a caller with a separate
    writer must lock around `append` and `query_range` together.

12. **Gaps and indexes the note does not define.**
    - *A gap longer than `keep`:* reset rather than fill millions of NaNs.
      Set `first = start - keep`, rounded to a bucket, and clear the rings.
      Filling would cost O(gap), bounded only by `keep`.
    - *`start < end`* (a repeat, or out of order): decide now whether to
      reject it or ignore the overlap. Aperture does not resend, so raising
      an error is the simpler rule.
    - *Counting gaps:* the script counts each gap (`gaps`, `:463-474`).
      `RollingSeries` should count the missing samples it filled, so the
      status bar can keep its number.

13. **The step 6 benchmark measures the wrong cost.** The lightspeed side is
    small (finding 14). The real cost of 20 redraws a second will be
    matplotlib: four or more axes, a `FillBetweenPolyCollection` refilled each
    frame (`mpl.py:229-233`), and an Agg draw. A band costs more to draw than
    the script's single line.
    *Change:* the gate should include one full `canvas.draw()` of the
    script's figure. Otherwise, state that it gates lightspeed only. The
    band-or-zig-zag choice (question 2) may come down to this number.

14. **Section 1 and 4.5 arithmetic: mostly right, one slip.** These checks
    were run on an unloaded machine (load 0.1).
    - *Memory:* 3.6M x 16 B = 57.6 MB (t, v) ✓. 3.6M x 8 B = 28.8 MB values ✓.
      `uint32` bits: 14.4 MB ✓. Levels at chunk 64: 56,250 level-0 buckets x
      20 B (two float64s and one uint32) = 1.1 MB, about 2.3 MB across all
      levels ✓.
    - *Per sensor is not the whole bill:* eight sensors at 1000 Hz is about
      230 MB of raw values. This is why question 5 matters.
    - *Level choice:* 1 h / 850 columns = 4,235 samples a bucket, which is
      level 6 (4096), about 880 buckets ✓. T to 2T buckets ✓ (`bucket_width`
      ≤ target < 2 x `bucket_width`), plus one for alignment.
    - *Worst raw case:* below 64 x T = 54,400 samples ✓. Reducing them
      measured 0.14 ms.
    - *The slip:* "ten views of five series at 20 redraws a second is ten
      thousand small reads" should be **one thousand queries** (about 3,000
      dataset slices).
    - *The script's own costs* match here: concatenating 3.6M samples took
      5 ms (4 ms claimed). A bare fmin+fmax over the hour takes 2 ms, so most
      of the 47 ms redraw is `minmax_downsample`'s reduceat and index search,
      not the reading. The conclusion stands.

15. **What the script keeps and loses (section 5).**
    - *Keeps:* the threads, the control port, the playout delay and its "up
      at once, down slowly" rule (`:411-415`), the y autoscale from the drawn
      points (`:433-436`), and the status bar counts.
    - *Loses:* `Trace` and `minmax_downsample` as said. Also the per-sensor
      `traces.pop` on a tick-box change (`:333`), which becomes dropping that
      sensor's series.
    - *Changes:* the "seconds ago" axis. Today it subtracts `ref` from x every
      frame (`:431`). With `Frame`s it is simpler to plot absolute host time,
      move `xlim` to `[ref - shown, ref]`, and label the ticks as seconds ago
      with a formatter. Then lightspeed's artists are used unmodified.
    - *Section 5 should also mention* that `x0` is the anchor's host time and
      `dx` is `row_dt` (finding 2).

### 10.2 The open questions

1. **A dropped row's kind:** use NAN_KIND for now. The bit layout leaves no
   free fixed bit (`status.py:33-36`; bits 2 and up belong to a `StatusMap`).
   If a plot ever needs to say "not received", give the live series its own
   `StatusMap` with an `absent` code for it. That fits the existing design,
   with no new bit.
2. **Band or zig-zag:** use the band, for one look with limelight. But decide
   after the draw benchmark (finding 13). The zig-zag through min and max in
   time order needs the order of the extremes, which the levels do not keep,
   so a `Frame` cannot serve the script's exact zig-zag. The note says it can;
   change that. It can serve a min/max alternation, which looks close.
3. **Status codes:** do not build them for the first version. Leave room in
   the API (`status=` on `append`, `status_map=` on the constructor) and store
   per-sample kinds only when a map is given (finding 7).
4. **`keep` in samples or seconds:** the API should take seconds, as
   `keep_seconds`, converted with `dx` and rounded up to whole level-0
   buckets. Expose `keep_samples` as a read-only property, since tests and
   ring sizes need the exact number.
5. **Memory:** store the raw values as float32 first: one line of code, half
   the memory, and no change to the query, which already converts to float64
   (`query.py:148`). Check first that the node's values are float32 or
   integers of up to 24 bits on the wire. A raw ring shorter than the levels
   makes `read_raw` partial and the zoom limit depend on age; leave that until
   a measurement shows the need.
6. **Two nodes on one axis:** nothing in the code needs it now. A stream row
   carries only the host's arrival `t` (`Core.hs:489`, the same `now` for
   every row of a node message, `:849`), not the node's clock. Leave this out
   of the first version.
7. **The data port at 1000 Hz:** batching is not needed for CPU, but it is
   worth doing in Aperture.
   - *How it is served:* Aperture already gets rows from the node in batches
     (`liveRows`, `Core.hs:838-850`) and splits each batch into one JSON line
     per row, each with the same `t`. Per reader, a `TBQueue` of 2000 lines
     drops lines when full and says how many with `{"dropped": n}`
     (`Ports.hs:294-306`). Each line is one `sendLazy` (`:124`).
   - *The Python cost:* parsing a typical 8-sensor line with `readline`,
     `json.loads` and a queue round trip measured about 13 us. At 1000
     lines/s that is about 1.3% of a core per reader.
   - *The risk:* the 2000-line queue is only 2 s at 1000 Hz. A script stalled
     for 2 s (a slow redraw, a GC pause, the window being dragged) loses rows.
     These show as gaps, which is the correct way to show them, but it is
     data lost.
   - *Recommendation:* add an optional batched form, one line per node
     message: `{"kind":"stream-rows","idx0":…,"step":…,"rows":[[…],…]}`, with
     the step (finding 2), asked for in the token line. Size the queue in
     seconds rather than lines. This also fits the per-tick append
     (finding 3).

### 10.3 Suggested changes to the steps

- **Step 1:** add the absolute-grid raw fallback (finding 1), the level choice
  from the unclamped window (finding 6), and `CachedSeries` with the old
  signatures kept (finding 8). These change finished series a little, so
  limelight's tests may need their expected values updated. Flag that before
  calling it "no behaviour change".
- **Step 2:** test against an absolute-grid numpy reference. Add a property
  test over random batch sizes, gaps and trims, a scroll test showing no
  flicker, and an aliasing test: a `QueryResult` is unchanged after a later
  `append`.
- **Step 6:** include matplotlib's draw in the gate, or say that it is left
  out.
