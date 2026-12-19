"""Level 1, two dimensions: ss.Array2D (doc/seriessource.md, section 18.1)."""

import hashlib
import os

import h5py
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image

import seriessource as ss
from seriessource.arrays2d import array2d_from_json

B = ss.BLOCK_ROWS


def _blocks(values):
    """The check numpy says `values` has: blocks of 65,536 values in C order."""
    flat = np.ascontiguousarray(values).reshape(-1)
    if flat.dtype.kind == "b":
        flat = flat.view(np.uint8)
    flat = flat.astype(flat.dtype.newbyteorder("<"))
    return [(len(flat[s:s + B]), hashlib.sha256(flat[s:s + B].tobytes()).hexdigest()) for s in range(0, len(flat), B)]


def _kinds(tmp_path, values):
    """The same values as hdf5, npy, raw and (when it can) an image file."""
    np.save(tmp_path / "a.npy", values)
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f.create_dataset("a", data=values, chunks=(min(7, values.shape[0]), min(5, values.shape[1])),
                         compression="gzip")
    stored = values.astype(values.dtype.newbyteorder(">")) if values.dtype.itemsize > 1 else values
    with open(tmp_path / "a.bin", "wb") as out:
        out.write(b"head")
        out.write(stored.tobytes())
    raw_type = ">" + values.dtype.str[1:] if values.dtype.itemsize > 1 else "|" + values.dtype.str[1:]
    specs = [ss.Array2D.npy(tmp_path / "a.npy"), ss.Array2D.hdf5(tmp_path / "a.h5", "a"),
             ss.Array2D.raw(tmp_path / "a.bin", raw_type, values.shape, offset=4)]
    if values.dtype in (np.uint8, np.uint16, np.float32, np.int32, np.bool_):
        Image.fromarray(values).save(tmp_path / "a.tif")
        specs.append(ss.Array2D.image(tmp_path / "a.tif"))
    return specs


# --- every kind reads what numpy does, and checks alike -----------------------------


@pytest.mark.parametrize("dtype", ["f8", "f4", "i2", "u2", "u1", "i8", "bool"])
def test_kinds_read_alike_and_check_alike(tmp_path, dtype):
    rng = np.random.default_rng(1)
    values = rng.integers(0, 2, size=(301, 457)).astype(dtype) if dtype == "bool" else \
        (rng.random((301, 457)) * 1000).astype(dtype)
    checks = []
    for spec in _kinds(tmp_path, values):
        checked = spec.checked()
        assert checked.shape == (301, 457)
        assert [(b.rows, b.sha256) for b in checked.check.blocks] == _blocks(values)
        checks.append(checked.check)
        with checked.open() as reader:
            assert reader.shape == (301, 457)
            expected = values.view(np.uint8) if dtype == "bool" else values
            assert reader.dtype == expected.dtype.newbyteorder("=")
            np.testing.assert_array_equal(reader.read(), expected)
            np.testing.assert_array_equal(reader.read(rows=slice(140, 150), columns=slice(-7, None)),
                                          expected[140:150, -7:])
    assert all(check == checks[0] for check in checks)  # one check whatever the container


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(rows=st.integers(1, 40), columns=st.integers(1, 5000), data=st.data())
def test_random_shapes_and_regions(tmp_path, rows, columns, data):
    values = np.arange(rows * columns, dtype=np.int32).reshape(rows, columns)
    with h5py.File(tmp_path / "r.h5", "w") as f:
        f["a"] = values
    np.save(tmp_path / "r.npy", values)
    top = data.draw(st.integers(0, rows))
    bottom = data.draw(st.integers(top, rows))
    left = data.draw(st.integers(0, columns))
    right = data.draw(st.integers(left, columns))
    for spec in (ss.Array2D.hdf5(tmp_path / "r.h5", "a"), ss.Array2D.npy(tmp_path / "r.npy")):
        for made in (spec, spec.checked()):
            with made.open() as reader:
                got = reader.read(rows=slice(top, bottom), columns=slice(left, right))
                np.testing.assert_array_equal(got, values[top:bottom, left:right])
                assert got.shape == (bottom - top, right - left)


def test_hdf5_reads_blocks_across_row_ends(tmp_path):
    values = np.arange(3 * 40_000, dtype=np.float64).reshape(3, 40_000)  # blocks end mid-row
    with h5py.File(tmp_path / "w.h5", "w") as f:
        f["a"] = values
    spec = ss.Array2D.hdf5(tmp_path / "w.h5", "/a").checked()
    assert [b.rows for b in spec.check.blocks] == [B, 120_000 - B]
    with spec.open() as reader:
        np.testing.assert_array_equal(reader.read(rows=slice(1, 2)), values[1:2])


def test_open_as_column_types(tmp_path):
    np.save(tmp_path / "u.npy", np.array([[1, 2], [3, 4]], dtype=np.uint16))
    np.save(tmp_path / "f.npy", np.array([[1.5, 2.0]], dtype=np.float32))
    np.save(tmp_path / "b.npy", np.array([[True, False]]))
    with ss.Array2D.npy(tmp_path / "u.npy").open("natural") as reader:
        assert reader.dtype == np.int64 and reader.read().tolist() == [[1, 2], [3, 4]]
    with ss.Array2D.npy(tmp_path / "f.npy").open("double") as reader:
        assert reader.read().dtype == np.float64
    with ss.Array2D.npy(tmp_path / "b.npy").open("boolean") as reader:
        assert reader.read().tolist() == [[1, 0]]
    with pytest.raises(ss.SourceChangedError, match="double column cannot be read from"):
        ss.Array2D.npy(tmp_path / "u.npy").open("double")
    for dtype in ("text", "datetime", "date", "calendarPeriod", "float"):
        with pytest.raises(ss.SpecError, match="opens as one of"):
            ss.Array2D.npy(tmp_path / "u.npy").open(dtype)


def test_a_bad_value_names_its_row_and_column(tmp_path):
    np.save(tmp_path / "n.npy", np.array([[1, 2, 3], [4, -5, 6]], dtype=np.int16))
    with ss.Array2D.npy(tmp_path / "n.npy").open("natural") as reader:
        with pytest.raises(ss.SourceChangedError, match="row 1, column 1: .* is not a whole number from 0"):
            reader.read()


# --- regions ------------------------------------------------------------------------


def test_regions_refused(tmp_path):
    np.save(tmp_path / "m.npy", np.zeros((10, 20)))
    with ss.Array2D.npy(tmp_path / "m.npy").open() as reader:
        assert reader.read(rows=slice(-3, None)).shape == (3, 20)
        assert reader.read(rows=slice(4, 4)).shape == (0, 20)
        assert reader.read(columns=slice(None, None, 1)).shape == (10, 20)
        for bad, error in ((slice(0, 10, 2), TypeError), (3, TypeError), (slice(0, 11), IndexError),
                           (slice(-11, None), IndexError), (slice(5, 4), IndexError), (slice(0.0, 3), TypeError)):
            with pytest.raises(error):
                reader.read(rows=bad)
        with pytest.raises(IndexError, match="never clipped"):
            reader.read(columns=slice(15, 25))


# --- refusals when opened ------------------------------------------------------------


def test_npy_refusals(tmp_path):
    np.save(tmp_path / "one.npy", np.zeros(5))
    np.save(tmp_path / "three.npy", np.zeros((2, 2, 2)))
    np.save(tmp_path / "f.npy", np.asfortranarray(np.zeros((3, 4))))
    np.save(tmp_path / "s.npy", np.array([["a"]]))
    np.save(tmp_path / "h.npy", np.zeros((2, 2), dtype=np.float16))
    np.save(tmp_path / "c.npy", np.zeros((2, 2), dtype=np.complex64))
    np.save(tmp_path / "empty.npy", np.zeros((0, 3)))
    for name, text in (("one", "1-D array; an Array2D is 2-D .a 1-D .npy is a column"),
                       ("three", "3-D array"), ("f", "Fortran order: save np.ascontiguousarray"),
                       ("s", "holds <U1 values"), ("h", "holds float16"), ("c", "holds complex64"),
                       ("empty", "0 × 3")):
        with pytest.raises(ss.SourceChangedError, match=text):
            ss.Array2D.npy(tmp_path / f"{name}.npy").open()
    # A Fortran-order array of one row is the C-order one: not refused.
    np.save(tmp_path / "row.npy", np.asfortranarray(np.zeros((1, 4))))
    ss.Array2D.npy(tmp_path / "row.npy").open().close()
    with open(tmp_path / "short.npy", "wb") as out:
        np.save(out, np.zeros((4, 4)))
    with open(tmp_path / "short.npy", "r+b") as out:
        out.truncate(os.path.getsize(tmp_path / "short.npy") - 8)
    with pytest.raises(ss.SourceChangedError, match="shorter than its header"):
        ss.Array2D.npy(tmp_path / "short.npy").open()


def test_hdf5_refusals(tmp_path):
    with h5py.File(tmp_path / "x.h5", "w") as f:
        f["one"] = np.zeros(3)
        f["three"] = np.zeros((2, 2, 2))
        f["text"] = np.array([["a", "b"]], dtype=h5py.string_dtype())
        f["compound"] = np.zeros((2, 2), dtype=[("a", "f8"), ("b", "i4")])
        f.create_dataset("enum", data=np.zeros((2, 2), dtype=np.int8),
                         dtype=h5py.enum_dtype({"a": 0, "b": 1}, basetype=np.int8))
        f.create_group("group")
    for name, text in (("one", "1-D: an Array2D is a 2-D dataset .a 1-D one is a column: ss.Hdf5"),
                       ("three", "is 3-D: an Array2D is a 2-D dataset"), ("text", "holds strings"),
                       ("compound", "holds .* values; an Array2D holds numbers"), ("enum", "is an enum"),
                       ("group", "has no dataset /group"), ("missing", "has no dataset /missing")):
        with pytest.raises(ss.SourceChangedError, match=text):
            ss.Array2D.hdf5(tmp_path / "x.h5", name).open()
    (tmp_path / "not.h5").write_bytes(b"not hdf5")
    with pytest.raises(ss.SourceChangedError, match="is not an HDF5 file"):
        ss.Array2D.hdf5(tmp_path / "not.h5", "a").open()


def test_raw_refusals(tmp_path):
    (tmp_path / "r.bin").write_bytes(bytes(100))
    with pytest.raises(ss.SourceChangedError, match="is 100 bytes; a 7 × 8 array of <u2 from byte 0 needs 112"):
        ss.Array2D.raw(tmp_path / "r.bin", "<u2", (7, 8)).open()
    with pytest.raises(ss.SourceChangedError, match="needs 104"):
        ss.Array2D.raw(tmp_path / "r.bin", "|u1", (10, 10), offset=4).open()
    ss.Array2D.raw(tmp_path / "r.bin", "|u1", (8, 10), offset=4).open().close()  # bytes after the array: fine


def test_spec_refusals(tmp_path):
    for make, text in (
            (lambda: ss.Array2D.raw("r.bin", "<u2", None), "needs its shape"),
            (lambda: ss.Array2D.raw("r.bin", "u2", (2, 2)), "byte order"),
            (lambda: ss.Array2D.raw("r.bin", "<u2", (2, 2), offset=-1), "offset"),
            (lambda: ss.Array2D.npy("a.npy", shape=(0, 3)), "has a zero"),
            (lambda: ss.Array2D.npy("a.npy", shape=(2**27, 2**26)), "2\\^53"),
            (lambda: ss.Array2D.npy("a.npy", shape=(3,)), "shape is .rows, columns."),
            (lambda: ss.Array2D.npy("a.npy", shape=(3.0, 2)), "shape is"),
            (lambda: ss.Array2D("npy", "a.npy", dataset="/a"), "dataset is not one of its fields"),
            (lambda: ss.Array2D("hdf5", "a.h5", channel="R", dataset="a"), "channel is not one of its fields"),
            (lambda: ss.Array2D("tiff", "a.tif"), "kind is one of hdf5, npy, raw, image"),
            (lambda: ss.Array2D.hdf5("a.h5", "/"), "dataset is the dataset's name"),
            (lambda: ss.Array2D.image("a.png", channel=""), "channel names one"),
            (lambda: ss.Array2D.npy("a.npy", check=ss.BlockCheck("f8", 0, [ss.Block(4, "0" * 64)])),
             "a check goes with the shape"),
            (lambda: ss.Array2D.npy("a.npy", shape=(2, 3), check=ss.BlockCheck("f8", 0, [ss.Block(4, "0" * 64)])),
             "covers 4 values; shape .2, 3. has 6"),
            (lambda: ss.Array2D.npy("a.npy", shape=(2, 3), check=ss.BlockCheck("f8", 0, [])),
             "covers 0 values; shape .2, 3. has 6"),
            (lambda: ss.Array2D.npy("a.npy", shape=(2, 2), check=ss.BlockCheck("f8", 1, [ss.Block(4, "0" * 64)])),
             "starts at block 0"),
            (lambda: ss.Array2D.raw("r.bin", "<u2", (2, 2), check=ss.BlockCheck("f8", 0, [ss.Block(4, "0" * 64)])),
             "cannot have a check made from f8"),
            (lambda: ss.Array2D.npy("a.npy", shape=(1, 1), check=ss.BlockCheck("str", 0, [ss.Block(1, "0" * 64)])),
             "check's dtype is one of"),
            (lambda: ss.BlockCheck("f8", 0, [ss.Block(5, "0" * 64), ss.Block(5, "0" * 64)]),
             "every block but the last"),
            (lambda: ss.Block(5, "nope"), "64 lower-case hex"),
    ):
        with pytest.raises(ss.SpecError, match=text):
            make()


def test_a_given_shape_or_type_that_differs_raises(tmp_path):
    np.save(tmp_path / "m.npy", np.zeros((3, 4)))
    with pytest.raises(ss.SourceChangedError, match="is 3 × 4, not the 4 × 3 its spec says"):
        ss.Array2D.npy(tmp_path / "m.npy", shape=(4, 3)).open()
    checked = ss.Array2D.npy(tmp_path / "m.npy").checked()
    np.save(tmp_path / "m.npy", np.zeros((3, 4), dtype=np.float32))
    with pytest.raises(ss.SourceChangedError, match="holds f4 values, not the f8 its check was made from"):
        checked.open()


# --- checks -------------------------------------------------------------------------


def test_an_edit_raises_when_its_block_is_read(tmp_path):
    values = np.arange(200_000, dtype=np.float64).reshape(400, 500)
    np.save(tmp_path / "m.npy", values)
    spec = ss.Array2D.npy(tmp_path / "m.npy").checked()
    edited = values.copy()
    edited[399, 499] = -1
    np.save(tmp_path / "m.npy", edited)
    os.utime(tmp_path / "m.npy")
    with spec.open() as reader:
        reader.read(rows=slice(0, 100))
        with pytest.raises(ss.SourceChangedError, match="block 3 of .* .values 196608 to 200000. is not what") as caught:
            reader.read(rows=slice(390, 400))
        assert caught.value.block == 3
    with pytest.raises(ss.SourceChangedError):
        spec.checked()  # a checked spec is verified, not checked anew


def test_a_file_changed_after_opening_raises(tmp_path):
    np.save(tmp_path / "m.npy", np.zeros((3, 4)))
    with ss.Array2D.npy(tmp_path / "m.npy").open() as reader:
        reader.read()
        with open(tmp_path / "m.npy", "ab") as out:
            out.write(b"more")
        with pytest.raises(ss.SourceChangedError, match="changed after it was opened"):
            reader.read()


def test_checked_twice_is_the_same(tmp_path):
    np.save(tmp_path / "m.npy", np.zeros((3, 4)))
    once = ss.Array2D.npy(tmp_path / "m.npy").checked()
    assert once.checked() is once


# --- JSON and identity --------------------------------------------------------------


def test_json_round_trip(tmp_path):
    np.save(tmp_path / "m.npy", np.zeros((3, 4)))
    (tmp_path / "r.bin").write_bytes(bytes(64))
    with h5py.File(tmp_path / "h.h5", "w") as f:
        f["g/a"] = np.zeros((2, 2))
    Image.fromarray(np.zeros((5, 6, 3), dtype=np.uint8)).save(tmp_path / "c.png")
    specs = [ss.Array2D.npy(tmp_path / "m.npy"), ss.Array2D.raw(tmp_path / "r.bin", ">i4", (4, 4), offset=0),
             ss.Array2D.hdf5(tmp_path / "h.h5", "g//a/"), ss.Array2D.image(tmp_path / "c.png", channel="B")]
    for spec in [*specs, *(s.checked() for s in specs)]:
        obj = spec.to_json(base=tmp_path)
        assert obj["file"] == {"kind": "path", "path": os.path.basename(str(spec.file))}
        assert array2d_from_json(obj, base=tmp_path) == spec
    assert specs[2].dataset == "/g/a"
    obj = specs[0].checked().to_json(base=tmp_path)
    assert obj["shape"] == [3, 4] and obj["check"]["blocks"][0] == {"values": 12, "sha256": obj["check"]["blocks"][0]["sha256"]}
    assert "firstBlock" not in obj["check"]
    with pytest.raises(ss.SpecError, match="has no field 'rows'"):
        array2d_from_json({**obj, "rows": [0, 12]}, base=tmp_path)
    with pytest.raises(ss.SpecError, match="has no field 'firstBlock'"):
        array2d_from_json({**obj, "check": {**obj["check"], "firstBlock": 0}}, base=tmp_path)
    with pytest.raises(ss.SpecError, match="has no field 'rows'"):
        array2d_from_json({**obj, "check": {**obj["check"], "blocks": [{"rows": 12, "sha256": "0" * 64}]}},
                          base=tmp_path)
    with pytest.raises(ss.SpecError, match="leads out of its document's folder"):
        array2d_from_json({"kind": "npy", "file": {"kind": "path", "path": "../m.npy"}}, base=tmp_path, confine=True)


def test_identity_follows_content_not_place(tmp_path):
    values = np.arange(12.0).reshape(3, 4)
    np.save(tmp_path / "a.npy", values)
    np.save(tmp_path / "b.npy", values)
    a, b = ss.Array2D.npy(tmp_path / "a.npy").checked(), ss.Array2D.npy(tmp_path / "b.npy").checked()
    assert a.identity() == b.identity()
    assert a.identity() != a.identity("double")
    np.save(tmp_path / "c.npy", values.T.copy())
    assert ss.Array2D.npy(tmp_path / "c.npy").checked().identity() != a.identity()  # the shape differs
    with a.open() as reader:
        assert reader.identity() == a.identity()
    unchecked = ss.Array2D.npy(tmp_path / "a.npy")
    assert unchecked.identity() != ss.Array2D.npy(tmp_path / "b.npy").identity()  # unchecked: its file's state
    # Byte order and offset are storage: a checked raw file's identity is its values'.
    (tmp_path / "le.bin").write_bytes(values.astype("<f8").tobytes())
    (tmp_path / "be.bin").write_bytes(b"xx" + values.astype(">f8").tobytes())
    le = ss.Array2D.raw(tmp_path / "le.bin", "<f8", (3, 4)).checked()
    be = ss.Array2D.raw(tmp_path / "be.bin", ">f8", (3, 4), offset=2).checked()
    assert le.identity() == be.identity()


# --- image files --------------------------------------------------------------------


@pytest.mark.parametrize("mode_values", [
    np.array([[0, 255], [7, 9]], dtype=np.uint8),
    np.array([[0, 65535], [7, 9]], dtype=np.uint16),
    np.array([[0.5, -1e30], [np.nan, 9]], dtype=np.float32),
    np.array([[-(2**31), 2**31 - 1], [7, 9]], dtype=np.int32),
    np.array([[True, False], [False, True]]),
])
@pytest.mark.parametrize("suffix", ["png", "tif"])
def test_one_channel_images(tmp_path, mode_values, suffix):
    if suffix == "png" and mode_values.dtype in (np.float32, np.int32):
        pytest.skip("PNG holds no float or 32-bit samples")
    Image.fromarray(mode_values).save(tmp_path / f"i.{suffix}")
    spec = ss.Array2D.image(tmp_path / f"i.{suffix}").checked()
    with spec.open() as reader:
        expected = mode_values.view(np.uint8) if mode_values.dtype == np.bool_ else mode_values
        assert reader.dtype == expected.dtype
        np.testing.assert_array_equal(reader.read(), expected)
    assert spec.check.dtype == ("b1" if mode_values.dtype == np.bool_ else mode_values.dtype.str[1:])


def test_row_zero_is_the_top(tmp_path):
    values = np.zeros((4, 3), dtype=np.uint8)
    values[0, :] = 200
    Image.fromarray(values).save(tmp_path / "top.png")
    with Image.open(tmp_path / "top.png") as image:
        assert image.getpixel((0, 0)) == 200  # Pillow's (x, y) = (0, 0) is the top left
    with ss.Array2D.image(tmp_path / "top.png").open() as reader:
        assert reader.read(rows=slice(0, 1)).tolist() == [[200, 200, 200]]


def test_a_reencoded_image_still_verifies(tmp_path):
    values = np.random.default_rng(2).integers(0, 65536, size=(300, 300)).astype(np.uint16)
    Image.fromarray(values).save(tmp_path / "a.png")
    spec = ss.Array2D.image(tmp_path / "a.png").checked()
    Image.fromarray(values).save(tmp_path / "a.png", compress_level=9)  # other bytes, the same values
    assert spec.checked() is spec
    Image.fromarray(values).save(tmp_path / "a.tif", compression="tiff_adobe_deflate")
    assert ss.Array2D.image(tmp_path / "a.tif").checked().check == spec.check
    changed = values.copy()
    changed[0, 0] ^= 1
    Image.fromarray(changed).save(tmp_path / "a.png")
    with pytest.raises(ss.SourceChangedError, match="block 0 .* is not what its check says"):
        spec.checked()


def test_channels(tmp_path):
    rgba = np.random.default_rng(3).integers(0, 256, size=(5, 7, 4)).astype(np.uint8)
    Image.fromarray(rgba, "RGBA").save(tmp_path / "c.png")
    for index, name in enumerate("RGBA"):
        with ss.Array2D.image(tmp_path / "c.png", channel=name).open() as reader:
            np.testing.assert_array_equal(reader.read(), rgba[:, :, index])
    with pytest.raises(ss.SourceChangedError, match="RGBA, with channels R, G, B, A: name one, such as channel='R'"):
        ss.Array2D.image(tmp_path / "c.png").open()
    with pytest.raises(ss.SourceChangedError, match="not 'L'"):
        ss.Array2D.image(tmp_path / "c.png", channel="L").open()
    Image.fromarray(rgba[:, :, 0]).save(tmp_path / "g.png")
    with pytest.raises(ss.SourceChangedError, match="has one channel .mode L.: leave channel out"):
        ss.Array2D.image(tmp_path / "g.png", channel="L").open()
    Image.fromarray(rgba[:, :, :3]).save(tmp_path / "c.jpg")
    with ss.Array2D.image(tmp_path / "c.jpg", channel="G").open() as reader:
        assert reader.shape == (5, 7) and reader.dtype == np.uint8  # JPEG: decoded values, lossy


def test_image_refusals(tmp_path):
    gray = np.zeros((6, 6), dtype=np.uint8)
    Image.fromarray(gray).convert("P").save(tmp_path / "p.png")
    pages = [Image.fromarray(gray), Image.fromarray(gray + 1)]
    pages[0].save(tmp_path / "pages.tif", save_all=True, append_images=pages[1:])
    pages[0].save(tmp_path / "anim.png", save_all=True, append_images=pages[1:])
    Image.fromarray(gray).save(tmp_path / "g.bmp")
    (tmp_path / "junk.png").write_bytes(b"not an image")
    for name, text in (("p.png", "palette image"), ("pages.tif", "holds 2 frames"), ("anim.png", "holds 2 frames"),
                       ("g.bmp", "is not an image Pillow reads as PNG, TIFF, JPEG"),
                       ("junk.png", "is not an image Pillow reads"), ("missing.png", "is not there")):
        with pytest.raises((ss.SourceChangedError, ss.SourceMissingError), match=text):
            ss.Array2D.image(tmp_path / name).open()


def _png(path, width, height, depth, colour, rows):
    """A PNG written by hand (no filter), for samples Pillow cannot write."""
    import struct
    import zlib

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    raw = b"".join(b"\0" + row for row in rows)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, depth, colour, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def test_16_bit_colour_refused_not_narrowed(tmp_path):
    values = np.arange(2 * 3 * 3, dtype=">u2").reshape(2, 3, 3) * 1000
    _png(tmp_path / "rgb16.png", 3, 2, 16, 2, [values[r].tobytes() for r in range(2)])
    with Image.open(tmp_path / "rgb16.png") as image:
        assert image.mode == "RGB"  # what Pillow would give: 8 bits a sample
    with pytest.raises(ss.SourceChangedError, match="more than 8 bits a sample in colour"):
        ss.Array2D.image(tmp_path / "rgb16.png", channel="R").open()


def test_decompression_bombs_are_pillows_to_refuse(tmp_path, monkeypatch):
    Image.fromarray(np.zeros((40, 40), dtype=np.uint8)).save(tmp_path / "big.png")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 500)  # 1,600 pixels: past twice the limit
    with pytest.raises(ss.SourceChangedError, match="decompression bomb"):
        ss.Array2D.image(tmp_path / "big.png").open()


def test_images_without_pillow(tmp_path, monkeypatch):
    import builtins

    Image.fromarray(np.zeros((2, 2), dtype=np.uint8)).save(tmp_path / "a.png")
    real = builtins.__import__

    def no_pil(name, *args, **kwargs):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pil)
    with pytest.raises(ss.Error, match=r"needs Pillow: pip install 'seriessource\[images\]'"):
        ss.Array2D.image(tmp_path / "a.png").open()


def test_array2d_is_not_a_column(tmp_path):
    np.save(tmp_path / "m.npy", np.zeros((3, 4)))
    assert not isinstance(ss.Array2D.npy(tmp_path / "m.npy"), ss.ArraySpec)
    with pytest.raises(ss.SpecError, match="level-1 spec"):
        ss.Part({"x": ss.Array2D.npy(tmp_path / "m.npy")})
