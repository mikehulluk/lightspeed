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
