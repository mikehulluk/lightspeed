# seriessource

Describe recorded array data where it lies, with no intermediate write: one
specification, in Python and JSON, read by lightspeed, timeseries.basis and
limelight. The design is [../doc/seriessource.md](../doc/seriessource.md).

Built so far (steps 1 and 2): level-1 array specs for HDF5, `.npy`, raw binary
and CSV files, with block checks, extents, the checks made at every open, and
downloads of `https` files (`ss.fetch`, `ss.downloads`; sign-in with the extra
`seriessource[signin]`, which adds `keyring` and `publicsuffixlist`).
