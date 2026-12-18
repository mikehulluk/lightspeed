"""Additions after the re-review: `files()` and `relocated()`, `ss.bundle`,
`PartReader.index_values`, `error.array`, `Table.array_identity`, index
constructors taking Python and numpy values, and `write_json_atomic`'s
permissions."""

import datetime as dt
import decimal
import hashlib
import json
import os
import stat
from fractions import Fraction

import h5py
import numpy as np
import pytest

import seriessource as ss
from seriessource.files import write_json_atomic
from seriessource.timeindex import Period, parse_period

UTC = dt.timezone.utc


# --------------------------------------------------------------- helpers


def _csv(path, rows=10):
    lines = ["t,a,b"] + [f"{i},{i * 0.5},{i * 2}" for i in range(rows)]
    path.write_text("\n".join(lines) + "\n")
    return path


def _mixed(folder):
    """A spec over a CSV (two columns of one file), an .npy, interleaved raw
    bytes, and an HDF5 file (a 2-D column, a field, strings): checked."""
    folder.mkdir(exist_ok=True)
    _csv(folder / "trial.csv", 70_000)
    np.save(folder / "ramp.npy", np.arange(140_000, dtype=">f4"))
    records = np.zeros(70_000, dtype=[("x", "<i2"), ("y", "<f8")])
    records["x"] = np.arange(70_000) % 1000
    records["y"] = np.arange(70_000) / 3
    records.tofile(folder / "pairs.bin")
    with h5py.File(folder / "run.h5", "w") as f:
        f["grid"] = np.arange(70_000 * 3, dtype=np.float64).reshape(70_000, 3)
        f["rec"] = records
        f["names"] = np.array([f"n{i % 7}" for i in range(70_000)], dtype=h5py.string_dtype())
        f["other"] = np.zeros(10)
    csv = lambda name: ss.CsvColumn(folder / "trial.csv", name)
    spec = ss.RecordingSpec("mixed", [
        ss.Table("csv", ss.RegularTime(step="1 ms"), [ss.Column("a", "double"), ss.Column("b", "integer")],
                 [ss.Part({"a": csv("a"), "b": csv("b")})]),
        ss.Table("npy", ss.RegularTime(step="1 ms"), [ss.Column("ramp", "double")],
                 [ss.Part({"ramp": ss.Npy(folder / "ramp.npy", rows=(1000, 70_000))})]),
        ss.Table("raw", ss.NoIndex(), [ss.Column("x", "integer"), ss.Column("y", "double")],
                 [ss.Part({"x": ss.Raw(folder / "pairs.bin", "<i2", stride=10, rows=(0, 69_000)),
                           "y": ss.Raw(folder / "pairs.bin", "<f8", offset=2, stride=10, rows=(1000, 70_000))})]),
        ss.Table("h5", ss.NoIndex(), [ss.Column("g", "double"), ss.Column("f", "integer"), ss.Column("n", "text")],
                 [ss.Part({"g": ss.Hdf5(folder / "run.h5", "/grid", column=1, rows=(0, 66_000)),
                           "f": ss.Hdf5(folder / "run.h5", "/rec", field="x", rows=(0, 66_000)),
                           "n": ss.Hdf5(folder / "run.h5", "/names", rows=(0, 66_000))})]),
    ])
    return spec.checked()


def _save(path, values=None):
    np.save(path, np.arange(10.0) if values is None else values)
    return path


def _npys(tmp_path, *counts):
    parts = []
    for number, count in enumerate(counts):
        path = tmp_path / f"p{number}.npy"
        np.save(path, np.arange(count, dtype=np.float64))
        parts.append(path)
    return parts


def _values(spec):
    out = {}
    with spec.open() as recording:
        for table in recording.tables:
            for part in table.parts():
                for name, source in part.arrays.items():
                    out[(table.name, part.number, name)] = source.read_range(0, source.length)
    return out


# --------------------------------------------------------------- files() and relocated()


def test_files_lists_local_files_once_in_order(tmp_path):
    spec = _mixed(tmp_path / "src")
    names = [os.path.basename(p) for p in spec.files()]
    assert names == ["trial.csv", "ramp.npy", "pairs.bin", "run.h5"]
    assert all(os.path.isabs(p) for p in spec.files())


def test_files_leaves_out_urls_and_refuses_an_unknown_self(tmp_path):
    url = ss.Url("https://example.org/r.npy", "0" * 64, 10)
    spec = ss.RecordingSpec("u", [ss.Table("t", ss.NoIndex(), [ss.Column("r", "double")],
                                           [ss.Part({"r": ss.Npy(url)})])])
    assert spec.files() == [] and spec.urls() == [url]
    selfish = ss.RecordingSpec("s", [ss.Table("t", ss.NoIndex(), [ss.Column("r", "double")],
                                              [ss.Part({"r": ss.Hdf5(ss.SELF, "/r")})])])
    with pytest.raises(ss.SpecError, match="file holding the spec"):
        selfish.files()


def test_files_names_a_writers_own_file_once_loaded(tmp_path):
    path = tmp_path / "w.h5"
    with ss.RecordingWriter(path, id="w") as writer:
        writer.table("w", time=ss.RegularTime(step="1 ms"), columns=[ss.Column("x", "double")])
        writer.write("w", {"x": np.arange(5.0)})
    spec = ss.load(path)
    assert spec.files() == [str(path)]


def test_relocated_moves_files_and_keeps_identity(tmp_path):
    spec = _mixed(tmp_path / "src")
    other = tmp_path / "elsewhere"
    other.mkdir()
    for name in ("trial.csv", "ramp.npy"):
        os.rename(tmp_path / "src" / name, other / name)
    moved = spec.relocated({str(tmp_path / "src" / "trial.csv"): other / "trial.csv",
                            tmp_path / "src" / "ramp.npy": str(other / "ramp.npy")})
    assert [os.path.dirname(p) for p in moved.files()] == [str(other), str(other), str(tmp_path / "src"),
                                                           str(tmp_path / "src")]
    assert moved.identity() == spec.identity()
    assert moved.content_sha256() == spec.content_sha256()
    moved.checked()  # every block still matches
    with pytest.raises(ss.SpecError, match="not a file this spec reads"):
        spec.relocated({tmp_path / "nothing.csv": tmp_path / "x.csv"})


def test_relocated_with_an_empty_mapping_is_the_same_spec(tmp_path):
    spec = _mixed(tmp_path / "src")
    assert spec.relocated({}) == spec


# --------------------------------------------------------------- error.array


def test_every_error_carries_its_array(tmp_path):
    assert ss.Error("x").array is None and ss.SpecError("x").array is None
    (path,) = _npys(tmp_path, 70_000)
    spec = ss.from_npy(path, step="1 s").checked()
    array = spec.tables[0].parts[0].arrays["p0"]
    os.unlink(path)
    with spec.open() as recording:
        (part,) = recording.table(spec.tables[0].name).parts()
        with pytest.raises(ss.SourceMissingError) as caught:
            part.arrays["p0"]
        assert caught.value.array == array
    np.save(path, np.arange(70_000, dtype=np.float64) + (np.arange(70_000) == 69_000))
    with spec.open() as recording:
        (part,) = recording.table(spec.tables[0].name).parts()
        source = part.arrays["p0"]
        assert source.array == array
        source.read_range(0, 10)
        with pytest.raises(ss.SourceChangedError) as caught:
            source.read_range(68_000, 70_000)
        assert caught.value.array == array and caught.value.block == 1


def test_a_check_of_values_carries_its_array(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("v,s\n1,0\n2,7\n")
    spec = ss.from_csv(path, step="1 s", status={"v": "s"}, codes=ss.VALID_INVALID)
    with spec.open() as recording:
        (part,) = recording.table(spec.tables[0].name).parts()
        with pytest.raises(ss.SourceChangedError, match="not declared") as caught:
            part.status["v"].read_range(0, 2)
        assert caught.value.array == spec.tables[0].parts[0].status["v"]


# --------------------------------------------------------------- array_identity


def test_array_identity_is_the_identity_level_2_reads(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("v,c,s\n1,2,0\n2,3,1\n")
    spec = ss.from_csv(path, step="1 s", types={"c": "category"}, categories={"c": {2: "two", 3: "three"}},
                       status={"v": "s"}, codes=ss.VALID_INVALID).checked()
    table = spec.tables[0]
    parts = spec.identity_json()["tables"][0]["parts"][0]
    assert table.array_identity(0, "arrays", "v") == parts["arrays"]["v"]
    assert table.array_identity(0, "arrays", "c") == table.parts[0].arrays["c"].identity("integer")
    assert table.array_identity(0, "status", "v") == parts["status"]["v"]
    assert table.array_identity(0, "status", "v") == table.parts[0].status["v"].identity("integer")
    with pytest.raises(KeyError):
        table.array_identity(0, "arrays", "nothing")
    with pytest.raises(KeyError):
        table.array_identity(0, "status", "c")
    with pytest.raises(ss.SpecError):
        table.array_identity(0, "columns", "v")
    with pytest.raises(IndexError):
        table.array_identity(1, "arrays", "v")
    with pytest.raises(IndexError):
        table.array_identity(-1, "arrays", "v")


# --------------------------------------------------------------- write_json_atomic


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
@pytest.mark.parametrize("umask", [0o022, 0o077, 0o002])
def test_write_json_atomic_gives_the_permissions_open_would(tmp_path, umask):
    old = os.umask(umask)
    try:
        write_json_atomic(str(tmp_path / "x.json"), {"a": 1})
        plain = tmp_path / "plain"
        plain.write_text("")
    finally:
        os.umask(old)
    mode = stat.S_IMODE(os.stat(tmp_path / "x.json").st_mode)
    assert mode == 0o666 & ~umask == stat.S_IMODE(os.stat(plain).st_mode)
    assert json.loads((tmp_path / "x.json").read_text()) == {"a": 1}
    assert sorted(os.listdir(tmp_path)) == ["plain", "x.json"]
