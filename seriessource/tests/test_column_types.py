"""Binary arrays opened as column types (section 7.1, "Column types")."""

import h5py
import numpy as np
import pytest

import seriessource as ss


def _npy(tmp_path, values, name="a.npy"):
    np.save(tmp_path / name, np.asarray(values))
    return ss.Npy(tmp_path / name)


def _read(spec, dtype, nullable=False):
    with spec.open(dtype, nullable=nullable) as array:
        return array.read_range(0, array.length)


def test_double_widens_floats_and_refuses_integers(tmp_path):
    out = _read(_npy(tmp_path, np.array([0.1, 2], dtype=np.float32)), "double")
    assert out.dtype == np.float64 and out[0] == np.float64(np.float32(0.1))
    with pytest.raises(ss.SourceChangedError, match="cannot be read from"):
        _npy(tmp_path, np.arange(3, dtype=np.int16), "i.npy").open("double")


def test_integers_give_int64(tmp_path):
    assert _read(_npy(tmp_path, np.arange(3, dtype=np.int16)), "integer").dtype == np.int64
    with pytest.raises(ss.SourceChangedError, match="from 0"):
        _read(_npy(tmp_path, np.array([1, -1], dtype=np.int8), "n.npy"), "natural")
    with pytest.raises(ss.SourceChangedError, match="64 signed bits"):
        _read(_npy(tmp_path, np.array([2**63], dtype=np.uint64), "u.npy"), "integer")


def test_nullable_integers_from_floats(tmp_path):
    out = _read(_npy(tmp_path, [1.0, np.nan, 3.0]), "integer", nullable=True)
    assert out.dtype == np.float64 and np.isnan(out[1])
    with pytest.raises(ss.SourceChangedError, match="row 1.*whole number"):
        _read(_npy(tmp_path, [1.0, 1.5], "f.npy"), "integer", nullable=True)
    with pytest.raises(ss.SourceChangedError, match="cannot be read from"):
        _npy(tmp_path, [1.0], "h.npy").open("integer")


def test_booleans(tmp_path):
    assert _read(_npy(tmp_path, np.array([0, 1], dtype=np.uint8)), "boolean").tolist() == [0, 1]
    with pytest.raises(ss.SourceChangedError, match="0 or 1"):
        _read(_npy(tmp_path, np.array([0, 2], dtype=np.uint8), "b.npy"), "boolean")
    out = _read(_npy(tmp_path, [1.0, np.nan, 0.0], "n.npy"), "boolean", nullable=True)
    assert out[0] == 1 and np.isnan(out[1])


def test_dates_and_datetimes(tmp_path):
    ns = np.array([0, 1_700_000_000_123_456_789, np.iinfo(np.int64).min], dtype=np.int64)
    out = _read(_npy(tmp_path, ns), "datetime", nullable=True)
    assert out.dtype == np.dtype("datetime64[ns]") and str(out[1]) == "2023-11-14T22:13:20.123456789" and np.isnat(out[2])
    with pytest.raises(ss.SourceChangedError, match="row 2 has no value"):
        _read(_npy(tmp_path, ns, "t.npy"), "datetime")
    days = _read(_npy(tmp_path, np.array([0, 19_000, np.iinfo(np.int32).min], dtype=np.int32), "d.npy"),
                 "date", nullable=True)
    assert str(days[1]) == "2022-01-08" and np.isnat(days[2])
    with pytest.raises(ss.SourceChangedError, match="cannot be read from"):
        _npy(tmp_path, ns, "x.npy").open("date")


def test_text_and_periods_from_hdf5(tmp_path):
    path = tmp_path / "s.h5"
    with h5py.File(path, "w") as f:
        f["t"] = np.array(["a", ""], dtype=h5py.string_dtype())
        f["p"] = np.array(["2024-01", "2024-13"], dtype=h5py.string_dtype())
    with ss.Hdf5(path, "/t").open("text") as text:
        assert list(text.read_strings(0, 2)) == ["a", ""]
    with ss.Hdf5(path, "/t").open("text", nullable=True) as text:
        assert list(text.read_strings(0, 2)) == ["a", None]
    with ss.Hdf5(path, "/p").open("calendarPeriod") as periods, pytest.raises(ss.SourceChangedError, match="row 1"):
        periods.read_strings(0, 2)
    with pytest.raises(ss.SourceChangedError, match="cannot be read from"):
        ss.Hdf5(path, "/t").open("double")


def test_typed_identity_matches_the_spec(tmp_path):
    spec = _npy(tmp_path, np.arange(3, dtype=np.int16)).checked()
    with spec.open("integer") as array:
        assert array.identity() == spec.identity("integer") == spec.identity("category") != spec.identity()


def test_checked_and_unchecked_give_the_same_typed_values(tmp_path):
    spec = _npy(tmp_path, np.array([3, 1, 2], dtype=np.int8))
    assert _read(spec, "integer").tolist() == _read(spec.checked(), "integer").tolist() == [3, 1, 2]


def test_json_integers_beyond_2_53_are_refused(tmp_path):
    spec = _npy(tmp_path, np.arange(3))
    obj = spec.to_json()
    obj["rows"] = [0, 2**53]
    with pytest.raises(ss.SpecError, match="2\\^53"):
        ss.array_from_json(obj)


def test_unchecked_identity_does_not_open_the_file(tmp_path, monkeypatch):
    spec = ss.CsvColumn(tmp_path / "a.csv", "x")
    (tmp_path / "a.csv").write_text("x\n1\n")
    before = spec.identity("double")
    monkeypatch.setattr(type(spec), "_make_core", lambda *a: (_ for _ in ()).throw(AssertionError("opened")))
    assert spec.identity("double") == before


@pytest.mark.parametrize("checked", [False, True])
def test_typed_hdf5_reads(tmp_path, checked):
    """Found in review: typed HDF5 reads converted before hashing and typing."""
    path = tmp_path / "t.h5"
    with h5py.File(path, "w") as f:
        f["i"] = np.array([1, -2], dtype=">i2")
        f["f"] = np.array([0.5, np.nan], dtype=np.float32)
        f["u"] = np.array([2**63 + 5], dtype=np.uint64)
        f["t"] = np.array([0, 10**18], dtype=np.int64)
        f["d"] = np.array([1, np.iinfo(np.int32).min], dtype=np.int32)
        f["b"] = np.array([True, False])

    def spec(name):
        s = ss.Hdf5(path, name)
        return s.checked() if checked else s

    assert _read(spec("i"), "integer").tolist() == [1, -2]
    assert _read(spec("f"), "double").dtype == np.float64
    with pytest.raises(ss.SourceChangedError, match="whole number"):
        _read(spec("f"), "integer", nullable=True)
    with pytest.raises(ss.SourceChangedError, match="64 signed bits"):
        _read(spec("u"), "integer")
    assert str(_read(spec("t"), "datetime")[1]) == "2001-09-09T01:46:40.000000000"
    days = _read(spec("d"), "date", nullable=True)
    assert str(days[0]) == "1970-01-02" and np.isnat(days[1])
    assert _read(spec("b"), "boolean").tolist() == [1, 0]
    with spec("i").open("integer") as reader:
        assert reader.identity() == spec("i").identity("integer")


def test_nullable_text_has_its_own_identity(tmp_path):
    path = tmp_path / "s.h5"
    with h5py.File(path, "w") as f:
        f["t"] = np.array(["a", ""], dtype=h5py.string_dtype())
    spec = ss.Hdf5(path, "/t").checked()
    assert spec.identity("text") != spec.identity("text", nullable=True)


def test_nullable_integer_beyond_2_53_raises(tmp_path):
    spec = _npy(tmp_path, np.array([2**53 + 1], dtype=np.int64))
    with pytest.raises(ss.SourceChangedError, match="exactly"):
        _read(spec, "integer", nullable=True)
