import json

import numpy as np
import pytest

import seriessource as ss


def _round_trip(spec, base):
    text = json.dumps(spec.to_json(base=base))
    return ss.array_from_json(json.loads(text), base=base)


def test_round_trips(tmp_path, ramp):
    specs = [
        ss.Npy(ramp),
        ss.Npy(ramp).checked(),
        ss.Raw(tmp_path / "d.bin", "<f4", offset=4, stride=8, rows=(0, 5)),
        ss.Hdf5(tmp_path / "r.h5", "/x", column=2),
        ss.Hdf5(tmp_path / "r.h5", "/c", field="force", rows=(1, 3)),
        ss.Hdf5(ss.Url("https://data.example/r.h5", "a" * 64, 10), "/x"),
    ]
    for spec in specs:
        assert _round_trip(spec, tmp_path) == spec


def test_only_what_was_set_is_written(tmp_path):
    assert ss.Raw(tmp_path / "d.bin", "<f4").to_json(base=tmp_path) == {
        "kind": "raw", "file": {"kind": "path", "path": "d.bin"}, "dtype": "<f4"}
    assert "offset" in ss.Raw(tmp_path / "d.bin", "<f4", offset=0).to_json()


def test_checked_json_form(ramp, tmp_path):
    obj = ss.Npy(ramp).checked().to_json(base=tmp_path)
    assert obj["rows"] == [0, 200_000]
    assert obj["check"]["kind"] == "blocks"
    assert obj["check"]["blocks"][0] == {"rows": 65536, "sha256": obj["check"]["blocks"][0]["sha256"]}


def test_self_round_trip(tmp_path):
    holder = tmp_path / "run.h5"
    spec = ss.Hdf5(holder, "/x")
    obj = spec.to_json(self_path=holder)
    assert obj["file"] == {"kind": "self"}
    assert ss.array_from_json(obj, self_path=holder) == spec
    with pytest.raises(ss.SpecError, match="not known"):
        ss.array_from_json(obj).open()


def test_unknown_fields_raise():
    with pytest.raises(ss.SpecError, match="no field 'colunm'"):
        ss.array_from_json({"kind": "hdf5", "file": {"kind": "path", "path": "a.h5"}, "dataset": "/x", "colunm": 1})


def test_wrong_types_raise():
    with pytest.raises(ss.SpecError):
        ss.array_from_json({"kind": "raw", "file": {"kind": "path", "path": "a"}, "dtype": "<f4", "offset": "4"})
    with pytest.raises(ss.SpecError):
        ss.array_from_json({"kind": "npy", "file": {"kind": "path", "path": "a"}, "rows": [0, True]})


def test_null_means_left_out(tmp_path):
    obj = {"kind": "raw", "file": {"kind": "path", "path": "d.bin"}, "dtype": "<f4", "offset": None, "check": None}
    assert ss.array_from_json(obj, base=tmp_path) == ss.Raw(tmp_path / "d.bin", "<f4")
