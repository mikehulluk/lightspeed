import json
import os

import numpy as np
import pytest

import seriessource as ss

B = ss.BLOCK_ROWS


# --- npy --------------------------------------------------------------------


def test_npy_reads(ramp):
    with ss.Npy(ramp).open() as array:
        assert isinstance(array, ss.ArraySource)
        assert array.length == 200_000
        assert array.dtype == np.float64
        np.testing.assert_array_equal(array.read_range(5, 10), [5, 6, 7, 8, 9])
        assert sum(len(block) for block in array.iter_blocks(70_000)) == 200_000


def test_rows_select(ramp):
    with ss.Npy(ramp, rows=(100, 110)).open() as array:
        assert array.length == 10
        np.testing.assert_array_equal(array.read_range(0, 3), [100, 101, 102])


def test_rows_past_the_end_raise(ramp):
    with pytest.raises(ss.SourceChangedError):
        ss.Npy(ramp, rows=(0, 300_000)).open()


def test_read_outside_the_array_raises(ramp):
    with ss.Npy(ramp).open() as array, pytest.raises(IndexError):
        array.read_range(0, 200_001)


def test_missing_file(tmp_path):
    with pytest.raises(ss.SourceMissingError):
        ss.Npy(tmp_path / "nothing.npy").open()


def test_checked_has_fixed_blocks(ramp):
    spec = ss.Npy(ramp).checked()
    assert spec.rows == (0, 200_000)
    assert spec.check.dtype == "f8"
    assert spec.check.first_block == 0
    assert [block.rows for block in spec.check.blocks] == [B, B, B, 200_000 - 3 * B]


def test_blocks_of_a_range_are_the_files_blocks(ramp):
    whole = ss.Npy(ramp).checked()
    part = ss.Npy(ramp, rows=(B + 10, 2 * B + 10)).checked()
    assert part.check.first_block == 1
    assert part.check.blocks[0] == whole.check.blocks[1]  # whole blocks are the file's
    assert part.check.blocks[1].rows == 10  # the last ends with the extent


def test_checked_values_read(ramp):
    with ss.Npy(ramp).checked().open() as array:
        np.testing.assert_array_equal(array.read_range(B - 2, B + 2), [B - 2, B - 1, B, B + 1])


def _poke(path, row, value, dtype=np.float64):
    data = np.load(path)
    data[row] = value
    stat = os.stat(path)
    np.save(path, data)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))  # keep the time, as rsync -t would


def test_a_changed_block_raises_when_read_not_before(ramp):
    spec = ss.Npy(ramp).checked()
    _poke(ramp, 2 * B + 5, -1.0)
    with spec.open() as array:
        np.testing.assert_array_equal(array.read_range(0, 3), [0, 1, 2])  # block 0 is fine
        with pytest.raises(ss.SourceChangedError, match="block 2"):
            array.read_range(2 * B, 2 * B + 1)


def test_a_change_after_opening_raises(ramp):
    with ss.Npy(ramp).open() as array:
        array.read_range(0, 1)
        _poke(ramp, 0, -1.0)
        os.utime(ramp)  # now the time moves
        with pytest.raises(ss.SourceChangedError):
            array.read_range(0, 1)


def test_type_change_raises(tmp_path):
    path = tmp_path / "a.npy"
    np.save(path, np.arange(10, dtype=np.float32))
    spec = ss.Npy(path).checked()
    np.save(path, np.arange(10, dtype=np.float32).view(np.int32))
    with pytest.raises(ss.SourceChangedError, match="i4"):
        spec.open()


def test_byte_order_does_not_change_a_check(tmp_path):
    little, big = tmp_path / "le.npy", tmp_path / "be.npy"
    values = np.linspace(0, 1, 1000)
    np.save(little, values.astype("<f8"))
    np.save(big, values.astype(">f8"))
    assert ss.Npy(little).checked().check == ss.Npy(big).checked().check
    assert ss.Npy(little).checked().identity() == ss.Npy(big).checked().identity()


def test_npy_must_be_1d(tmp_path):
    path = tmp_path / "a.npy"
    np.save(path, np.zeros((3, 3)))
    with pytest.raises(ss.SourceChangedError, match="1-D"):
        ss.Npy(path).open()


# --- identity ---------------------------------------------------------------


def test_identity_of_a_checked_copy_is_the_same(tmp_path, ramp):
    copy = tmp_path / "elsewhere" / "copy.npy"
    copy.parent.mkdir()
    copy.write_bytes(ramp.read_bytes())
    assert ss.Npy(ramp).checked().identity() == ss.Npy(copy).checked().identity()


def test_unchecked_identity_follows_the_file(ramp):
    spec = ss.Npy(ramp)
    before = spec.identity()
    os.utime(ramp, ns=(1, 1))
    assert spec.identity() != before


# --- raw --------------------------------------------------------------------


def test_raw_interleaved(tmp_path):
    path = tmp_path / "dump.bin"
    pairs = np.zeros(100, dtype=[("x", "<f4"), ("y", "<f4")])
    pairs["x"] = np.arange(100)
    pairs["y"] = -np.arange(100)
    path.write_bytes(pairs.tobytes() + b"\x00\x00")  # and half a record
    x = ss.Raw(path, "<f4", offset=0, stride=8)
    y = ss.Raw(path, "<f4", offset=4, stride=8)
    with x.open() as xs, y.open() as ys:
        assert xs.length == 100 and ys.length == 100
        np.testing.assert_array_equal(xs.read_range(0, 3), [0, 1, 2])
        np.testing.assert_array_equal(ys.read_range(97, 100), [-97, -98, -99])
    assert x.checked().check.blocks[0].sha256 != y.checked().check.blocks[0].sha256


def test_raw_stride_less_than_itemsize():
    with pytest.raises(ss.SpecError):
        ss.Raw("x.bin", "<f8", stride=4)


def test_raw_not_a_plain_type():
    with pytest.raises(ss.SpecError):
        ss.Raw("x.bin", "U3")


def test_raw_extent_may_grow_but_not_shrink(tmp_path):
    path = tmp_path / "log.bin"
    path.write_bytes(np.arange(10, dtype="<i4").tobytes())
    spec = ss.Raw(path, "<i4").checked()
    with spec.open() as array:
        with open(path, "ab") as handle:
            handle.write(np.arange(10, 20, dtype="<i4").tobytes())
        np.testing.assert_array_equal(array.read_range(8, 10), [8, 9])  # grew: fine
        with open(path, "r+b") as handle:
            handle.truncate(20)
        with pytest.raises(ss.SourceChangedError, match="no longer holds"):
            array.read_range(0, 1)


def test_raw_without_extent_raises_on_growth(tmp_path):
    path = tmp_path / "log.bin"
    path.write_bytes(np.arange(10, dtype="<i4").tobytes())
    with ss.Raw(path, "<i4").open() as array:
        with open(path, "ab") as handle:
            handle.write(b"\x00" * 4)
        with pytest.raises(ss.SourceChangedError, match="changed after"):
            array.read_range(0, 1)


def test_replaced_file_raises(tmp_path):
    path = tmp_path / "log.bin"
    path.write_bytes(np.arange(10, dtype="<i4").tobytes())
    with ss.Raw(path, "<i4", rows=(0, 10)).open() as array:
        replacement = tmp_path / "new.bin"
        replacement.write_bytes(np.arange(20, dtype="<i4").tobytes())
        os.replace(replacement, path)
        with pytest.raises(ss.SourceChangedError, match="replaced"):
            array.read_range(0, 1)


# --- spec rules -------------------------------------------------------------


def test_check_needs_rows(ramp):
    check = ss.Npy(ramp).checked().check
    with pytest.raises(ss.SpecError, match="needs rows"):
        ss.Npy(ramp, check=check)


def test_check_first_block_must_match(ramp):
    check = ss.Npy(ramp).checked().check
    with pytest.raises(ss.SpecError, match="firstBlock"):
        ss.Npy(ramp, rows=(B + 1, B + 2), check=check)


def test_check_must_list_exactly_the_blocks_of_the_extent(ramp):
    short = ss.Npy(ramp, rows=(0, 10)).checked().check
    with pytest.raises(ss.SpecError, match="overlaps 2"):
        ss.Npy(ramp, rows=(0, B + 1), check=short)
    whole = ss.Npy(ramp).checked().check
    with pytest.raises(ss.SpecError, match="overlaps 1"):
        ss.Npy(ramp, rows=(0, 10), check=whole)


def test_check_must_cover_the_extent(ramp):
    check = ss.BlockCheck("f8", 0, (ss.Block(10, "0" * 64),))
    with pytest.raises(ss.SpecError, match="not to the extent's end"):
        ss.Npy(ramp, rows=(0, 11), check=check)
    with pytest.raises(ss.SpecError, match="not to the extent's end"):
        ss.Npy(ramp, rows=(0, 9), check=check)
