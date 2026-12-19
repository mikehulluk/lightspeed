"""PROPOSAL (doc/seriessource.md, section 18): N-dimensional arrays at level 1.

Not built yet. This is the interface to build to, shown to the owner first;
the code is in `proposal()`, which is never called, so the examples test
still passes. When step N1 is built, the wrapper goes and the script runs.

Every level-1 array has rows (its first axis) and a row shape (its other
axes): a 1-D array is the case row_shape == (). Checks hash blocks of 65,536
values in C order, so a single image, a stack of frames and a column are
checked the same way, and frames appended to a raw file keep every earlier
block.

Run (once built): uv run --with h5py python examples/l1/08_nd_arrays.py
"""


def proposal() -> None:
    import tempfile
    from pathlib import Path

    import h5py
    import numpy as np

    import seriessource as ss

    rng = np.random.default_rng(0)
    frames = rng.integers(0, 4096, size=(50, 480, 640), dtype=np.uint16)   # a camera: 50 frames
    image = rng.random((300, 400))                                         # one image

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)

        # 1. HDF5: a dataset of any rank. Rows are the first axis.
        with h5py.File(folder / "camera.h5", "w") as f:
            f.create_dataset("frames", data=frames, chunks=(1, 480, 640), compression="gzip")
        spec = ss.Hdf5(folder / "camera.h5", "/frames").checked()
        print(spec.rows, spec.check.row_shape, len(spec.check.blocks))
        # -> (0, 50) (480, 640) 235            50 x 480 x 640 values / 65,536 per block

        with spec.open() as array:
            print(array.length, array.row_shape, array.shape, array.dtype)
            # -> 50 (480, 640) (50, 480, 640) uint16
            assert np.array_equal(array.read_range(10, 12), frames[10:12])          # two whole frames
            crop = array.read_region(np.s_[10, 100:300, :])                          # frame 10, rows 100 to 300
            assert np.array_equal(crop, frames[10, 100:300, :])
            for slab in array.iter_blocks(16):                                       # 16 frames at a time
                assert slab.shape[1:] == (480, 640)
            try:
                array.read_region(np.s_[::2])                                        # steps: not offered
            except TypeError as error:
                print("refused:", error)
            try:
                array.read_region(np.s_[0, 470:490])                                 # past the edge: never clipped
            except IndexError as error:
                print("refused:", error)

        # Column types work cell by cell.
        with spec.open("double") as array:
            print(array.read_range(0, 1).dtype)                                      # -> float64

        # 2. select: part of each row. Replaces Hdf5(column=).
        one_pixel = ss.Hdf5(folder / "camera.h5", "/frames", select={1: 240, 2: 320})   # a 1-D array over frames
        band = ss.Hdf5(folder / "camera.h5", "/frames", select={1: (100, 300)})        # every frame, cropped
        with one_pixel.open() as pixel, band.open() as cropped:
            print(pixel.shape, cropped.shape)                                        # -> (50,) (50, 200, 640)
        print(band.to_json())
        # -> {'kind': 'hdf5', 'file': {...}, 'dataset': '/frames', 'select': [{'axis': 1, 'range': [100, 300]}]}

        # 3. .npy: the header gives the shape. A single image is 300 rows of 400.
        np.save(folder / "image.npy", image)
        with ss.Npy(folder / "image.npy").checked().open() as array:
            print(array.shape)                                                       # -> (300, 400)
        np.save(folder / "fortran.npy", np.asfortranarray(image))
        try:
            ss.Npy(folder / "fortran.npy").open()
        except ss.SourceChangedError as error:
            print("refused:", error)   # ... is in Fortran order: save np.ascontiguousarray(a), or describe it as raw

        # 4. raw: give the row shape. Here a 512-byte file header, and a 512-byte
        #    header before each frame: stride is a frame and its header.
        with open(folder / "frames.bin", "wb") as out:
            out.write(b"\0" * 512)
            for frame in frames:
                out.write(b"\0" * 512)
                out.write(frame.astype("<u2").tobytes())
        raw = ss.Raw(folder / "frames.bin", dtype="<u2", row_shape=(480, 640),
                     offset=1024, stride=512 + 480 * 640 * 2).checked()
        with raw.open() as array:
            assert np.array_equal(array.read_range(0, 50), frames)
        # Same values, same blocks, whatever the container, byte order or compression.
        print(raw.check.blocks == spec.check.blocks)                                # -> True

        # 5. Frames appended: earlier blocks keep their check; the extent reads its 50.
        with open(folder / "frames.bin", "ab") as out:
            out.write(b"\0" * 512)
            out.write(frames[0].astype("<u2").tobytes())
        with raw.open() as array:
            print(array.length)                                                      # -> 50
        print(ss.Raw(folder / "frames.bin", dtype="<u2", row_shape=(480, 640),
                     offset=1024, stride=512 + 480 * 640 * 2).checked().rows)       # -> (0, 51)

        # 6. An edit in place raises when its block is read, as for columns.
        with h5py.File(folder / "camera.h5", "r+") as f:
            f["frames"][7, 0, 0] += 1
        try:
            with spec.open() as array:
                array.read_range(7, 8)
        except ss.SourceChangedError as error:
            print("after an edit:", error)       # block 32 of camera.h5:/frames (values ...) is not what its check says

        # 7. The JSON form: blocks count values, and the check says the row shape.
        print(raw.to_json(base=folder))
        # -> {'kind': 'raw', 'file': {'kind': 'path', 'path': 'frames.bin'}, 'dtype': '<u2',
        #     'rowShape': [480, 640], 'offset': 1024, 'stride': 614912, 'rows': [0, 50],
        #     'check': {'kind': 'blocks', 'dtype': 'u2', 'rowShape': [480, 640], 'firstBlock': 0,
        #               'blocks': [{'values': 65536, 'sha256': '...'}, ...]}}


print("PROPOSAL (doc section 18): N-D arrays at level 1; not built yet, so nothing runs")
