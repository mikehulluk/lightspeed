"""Two-dimensional arrays at level 1 (doc/seriessource.md, section 18.1).

An `ss.Array2D` is one whole 2-D array in one file: an HDF5 dataset, an
`.npy`, a raw file with an offset and a shape, or an image file (PNG, TIFF,
JPEG; read with Pillow). Columns (`ss.Hdf5`, `ss.Npy`, `ss.Raw`) do not
change. Checks hash blocks of 65,536 values in C order, so the same values
give the same check in any container.

Run: uv run --with h5py --with Pillow python examples/l1/08_two_d_arrays.py
"""

import tempfile
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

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
        assert np.array_equal(array.read(rows=slice(-10, None)), image[-10:])   # from the end, as numpy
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
    with raw.open("natural") as array:                 # a column type (7.1), cell by cell
        print(array.read(rows=slice(0, 1)).dtype)      # -> int64
    try:
        raw.open("double")                             # a double column is read from floats only (7.1)
    except ss.SourceChangedError as error:
        print("refused:", error)

    # 4. Image files, decoded with Pillow: one channel, row 0 the top. A
    #    16-bit PNG and the same frame as a compressed TIFF have the raw
    #    file's blocks: a check is of the decoded values, not the bytes.
    Image.fromarray(frame).save(folder / "frame.png")
    Image.fromarray(frame).save(folder / "frame.tif", compression="tiff_lzw")
    png = ss.Array2D.image(folder / "frame.png").checked()
    tif = ss.Array2D.image(folder / "frame.tif").checked()
    print(png.shape, png.check.dtype, png.check.blocks == tif.check.blocks == raw.check.blocks)
    # -> (480, 640) u2 True
    rgb = (rng.random((60, 80, 3)) * 255).astype(np.uint8)
    Image.fromarray(rgb).save(folder / "photo.png")
    try:
        ss.Array2D.image(folder / "photo.png").open()
    except ss.SourceChangedError as error:
        print("refused:", error)     # photo.png is RGB, with channels R, G, B: name one, such as channel='R'
    with ss.Array2D.image(folder / "photo.png", channel="G").open() as array:
        assert np.array_equal(array.read(), rgb[:, :, 1])
    pages = [Image.fromarray(frame[:100]), Image.fromarray(frame[100:200])]
    pages[0].save(folder / "pages.tif", save_all=True, append_images=pages[1:])
    try:
        ss.Array2D.image(folder / "pages.tif").open()
    except ss.SourceChangedError as error:
        print("refused:", error)     # pages.tif holds 2 frames (a multi-page TIFF or an animation)

    # 5. Fortran order: refused for .npy; a raw file in Fortran order is
    #    the C-order array of the reversed shape, its transpose.
    np.save(folder / "fortran.npy", np.asfortranarray(image))
    try:
        ss.Array2D.npy(folder / "fortran.npy").open()
    except ss.SourceChangedError as error:
        print("refused:", error)     # ... is in Fortran order: save np.ascontiguousarray(a), or describe it as raw
    np.asfortranarray(frame).ravel(order="K").astype("<u2").tofile(folder / "fortran.bin")
    with ss.Array2D.raw(folder / "fortran.bin", dtype="<u2", shape=(640, 480)).open() as array:
        assert np.array_equal(array.read(), frame.T)

    # 6. An edit in place raises when its block is read.
    with h5py.File(folder / "maps.h5", "r+") as f:
        f["height"][299, 399] += 1
    with from_hdf5.open() as array:
        array.read(rows=slice(0, 10))                  # block 0: unchanged, fine
        try:
            array.read(rows=slice(290, 300))
        except ss.SourceChangedError as error:
            print("after an edit:", error)   # block 1 of maps.h5:/height (values 65536 to 120000) is not what its check says

    # 7. The JSON form: the shape, and blocks that count values.
    print(raw.to_json(base=folder))
    # -> {'kind': 'raw', 'file': {'kind': 'path', 'path': 'frame.bin'}, 'dtype': '<u2', 'offset': 512,
    #     'shape': [480, 640],
    #     'check': {'kind': 'blocks', 'dtype': 'u2', 'blocks': [{'values': 65536, 'sha256': '...'}, ...]}}
    print(png.to_json(base=folder)["kind"], ss.Array2D.image(folder / "photo.png", channel="G").to_json()["channel"])
    # -> image G
