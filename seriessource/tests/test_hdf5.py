import h5py
import numpy as np
import pytest

import seriessource as ss

B = ss.BLOCK_ROWS


@pytest.fixture
def run(tmp_path):
    path = tmp_path / "run.h5"
    with h5py.File(path, "w") as f:
        f["x"] = np.arange(100_000, dtype=np.float32)
        f["wide"] = np.arange(30, dtype=np.int16).reshape(10, 3)
        compound = np.zeros(5, dtype=[("t", "<f8"), ("force", "<f4")])
        compound["force"] = [1, 2, 3, 4, 5]
        f["c"] = compound
        f["names"] = np.array(["idle", "run", "ünïcode"], dtype=h5py.string_dtype())
        f["fixed"] = np.array([b"ab", b"c"], dtype="S4")
        f["flags"] = np.array([True, False, True])
    return path


def test_1d(run):
    with ss.Hdf5(run, "/x").open() as array:
        assert array.length == 100_000 and array.dtype == np.float32
        np.testing.assert_array_equal(array.read_range(B - 1, B + 1), [B - 1, B])


def test_column_and_field(run):
    with ss.Hdf5(run, "/wide", column=1).open() as array:
        np.testing.assert_array_equal(array.read_range(0, 3), [1, 4, 7])
    with ss.Hdf5(run, "/c", field="force").open() as array:
        assert array.dtype == np.float32
        np.testing.assert_array_equal(array.read_range(0, 5), [1, 2, 3, 4, 5])


def test_strings(run):
    with ss.Hdf5(run, "/names").open() as names:
        assert isinstance(names, ss.StringSource)
        assert list(names.read_strings(0, 3)) == ["idle", "run", "ünïcode"]
    assert ss.Hdf5(run, "/names").checked().check.dtype == "str"


def test_fixed_and_variable_strings_hash_alike(tmp_path):
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    with h5py.File(a, "w") as f:
        f["s"] = np.array([b"ab", b"c"], dtype="S4")
    with h5py.File(b, "w") as f:
        f["s"] = np.array(["ab", "c"], dtype=h5py.string_dtype())
    assert ss.Hdf5(a, "/s").checked().check == ss.Hdf5(b, "/s").checked().check


def test_booleans(run):
    spec = ss.Hdf5(run, "/flags").checked()
    assert spec.check.dtype == "b1"
    with spec.open() as flags:
        np.testing.assert_array_equal(flags.read_range(0, 3), [True, False, True])


def test_a_value_changed_in_place_raises(run):
    spec = ss.Hdf5(run, "/x").checked()
    with h5py.File(run, "r+") as f:
        f["x"][B + 3] = -1
    with spec.open() as array:
        array.read_range(0, 10)
        with pytest.raises(ss.SourceChangedError, match="block 1"):
            array.read_range(B, B + 1)


def test_compression_does_not_change_a_check(tmp_path):
    plain, packed = tmp_path / "plain.h5", tmp_path / "packed.h5"
    values = np.random.default_rng(0).normal(size=70_000)
    with h5py.File(plain, "w") as f:
        f["y"] = values
    with h5py.File(packed, "w") as f:
        f.create_dataset("y", data=values, compression="gzip", shuffle=True, chunks=(1000,))
    assert ss.Hdf5(plain, "/y").checked().identity() == ss.Hdf5(packed, "/y").checked().identity()


@pytest.mark.parametrize("dataset, column, field, message", [
    ("/nope", None, None, "no dataset"),
    ("/wide", None, None, "name a column"),
    ("/wide", 3, None, "no column 3"),
    ("/x", 0, None, "2-D"),
    ("/c", None, "nope", "no field"),
])
def test_selection_errors(run, dataset, column, field, message):
    with pytest.raises(ss.SourceChangedError, match=message):
        ss.Hdf5(run, dataset, column=column, field=field).open()
