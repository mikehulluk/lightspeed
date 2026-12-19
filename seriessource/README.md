# seriessource

Describe recorded array data where it lies, with no intermediate write: one
specification, in Python and JSON, read by lightspeed, timeseries.basis and
limelight. The design is [../doc/seriessource.md](../doc/seriessource.md).

Built so far (steps 1 and 2): level-1 array specs for HDF5, `.npy`, raw binary
and CSV files, with block checks, extents, the checks made at every open, and
downloads of `https` files (`ss.downloads.fetch`, `ss.downloads`; sign-in with the extra
`seriessource[signin]`, which adds `keyring` and `publicsuffixlist`).

Since built: recordings (`RecordingSpec`), templates, following and
`RecordingWriter` (doc sections 7 to 12). Two-dimensional arrays
(`ss.Array2D`: an HDF5 dataset, an `.npy`, a raw file, or a PNG, TIFF or
JPEG image read with the extra `seriessource[images]`, which adds Pillow)
and a recording's `images`, written with `out.image` (doc section 18).
`ss.axis_kind` and `ss.is_color` give the kind of axis a table or image
axis is drawn on and seriessource's colour rule, for figure packages.
Examples are in [examples/](examples/README.md).
