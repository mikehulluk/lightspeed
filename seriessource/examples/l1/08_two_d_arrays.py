"""PROPOSAL (doc/seriessource.md, section 18): two-dimensional arrays at level 1.

Not built yet. This is the interface to build to, shown to the owner first;
the code is in `proposal()`, which is never called, so the examples test
still passes. When step A1 is built, the wrapper goes and the script runs.

An `ss.Array2D` is one whole 2-D array in one file: an HDF5 dataset, an
`.npy`, or a raw file with an offset and a shape. Columns (`ss.Hdf5`,
`ss.Npy`, `ss.Raw`) do not change. Checks hash blocks of 65,536 values in
C order, so the same image gives the same check in any container.

Run (once built): uv run --with h5py python examples/l1/08_two_d_arrays.py
"""


def proposal() -> None:
    import tempfile
    from pathlib import Path

    import h5py
    import numpy as np

    import seriessource as ss

    rng = np.random.default_rng(0)
    image = rng.random((300, 400))                                        # a map, float64
    frame = rng.integers(0, 4096, size=(480, 640), dtype=np.uint16)       # one camera frame

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)

        # 1. .npy: the header gives the shape.
        np.save(folder / "map.npy", image)
        spec = ss.Array2D.npy(folder / "map.npy").checked()
        print(spec.shape, len(spec.check.blocks))          # -> (300, 400) 2     120,000 values / 65,536
        with spec.open() as array:                         # an Array2DReader
            print(array.shape, array.dtype)                # -> (300, 400) float64
            assert np.array_equal(array.read(), image)
            part = array.read(rows=slice(100, 200), columns=slice(0, 50))
            assert np.array_equal(part, image[100:200, 0:50])
            try:
                array.read(rows=slice(0, 300, 2))          # steps: not offered
            except TypeError as error:
                print("refused:", error)
            try:
                array.read(columns=slice(390, 410))        # past the edge: never clipped
            except IndexError as error:
                print("refused:", error)

        # 2. HDF5: a dataset of exactly two dimensions. Chunks and
        #    compression change nothing: the same values, the same blocks.
        with h5py.File(folder / "maps.h5", "w") as f:
            f.create_dataset("height", data=image, chunks=(64, 64), compression="gzip")
            f["stack"] = np.stack([frame, frame])
        from_hdf5 = ss.Array2D.hdf5(folder / "maps.h5", "/height").checked()
        print(from_hdf5.check.blocks == spec.check.blocks)                  # -> True
        try:
            ss.Array2D.hdf5(folder / "maps.h5", "/stack").open()
        except ss.SourceChangedError as error:
            print("refused:", error)     # maps.h5:/stack is 3-D: an Array2D is a 2-D dataset

        # 3. raw: give the shape and where it starts. A 512-byte header here.
        with open(folder / "frame.bin", "wb") as out:
            out.write(b"\0" * 512)
            out.write(frame.astype("<u2").tobytes())
        raw = ss.Array2D.raw(folder / "frame.bin", dtype="<u2", shape=(480, 640), offset=512).checked()
        with raw.open() as array:
            assert np.array_equal(array.read(), frame)
        with raw.open("double") as array:                  # a column type, cell by cell
            print(array.read(rows=slice(0, 1)).dtype)      # -> float64

        # 4. Fortran order: refused for .npy; a raw file in Fortran order is
        #    the C-order array of the reversed shape, its transpose.
        np.save(folder / "fortran.npy", np.asfortranarray(image))
        try:
            ss.Array2D.npy(folder / "fortran.npy").open()
        except ss.SourceChangedError as error:
            print("refused:", error)     # ... is in Fortran order: save np.ascontiguousarray(a), or describe it as raw
        np.asfortranarray(frame).ravel(order="K").astype("<u2").tofile(folder / "fortran.bin")
        with ss.Array2D.raw(folder / "fortran.bin", dtype="<u2", shape=(640, 480)).open() as array:
            assert np.array_equal(array.read(), frame.T)

        # 5. An edit in place raises when its block is read.
        with h5py.File(folder / "maps.h5", "r+") as f:
            f["height"][299, 399] += 1
        with from_hdf5.open() as array:
            array.read(rows=slice(0, 10))                  # block 0: unchanged, fine
            try:
                array.read(rows=slice(290, 300))
            except ss.SourceChangedError as error:
                print("after an edit:", error)   # block 1 of maps.h5:/height (values 65,536 to 120,000) is not what its check says

        # 6. The JSON form: the shape, and blocks that count values.
        print(raw.to_json(base=folder))
        # -> {'kind': 'raw', 'file': {'kind': 'path', 'path': 'frame.bin'}, 'dtype': '<u2',
        #     'shape': [480, 640], 'offset': 512,
        #     'check': {'kind': 'blocks', 'dtype': 'u2', 'blocks': [{'values': 65536, 'sha256': '...'}, ...]}}


print("PROPOSAL (doc section 18): 2-D arrays at level 1; not built yet, so nothing runs")
