# seriessource

Describe recorded array data where it lies, with no intermediate write: one
specification, in Python and JSON, read by lightspeed, timeseries.basis and
limelight. The design is [../doc/seriessource.md](../doc/seriessource.md).

Built so far (step 1): level-1 array specs for HDF5, `.npy` and raw binary
files, with block checks, extents, the checks made at every open, and
downloads of `https` files.
