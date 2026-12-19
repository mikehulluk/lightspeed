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


def test_null_is_refused(tmp_path):
    obj = {"kind": "raw", "file": {"kind": "path", "path": "d.bin"}, "dtype": "<f4", "offset": None}
    with pytest.raises(ss.SpecError, match="'offset' is null; null is never a value"):
        ss.array_from_json(obj, base=tmp_path)
    del obj["offset"]
    assert ss.array_from_json(obj, base=tmp_path) == ss.Raw(tmp_path / "d.bin", "<f4")


@pytest.mark.parametrize("text, place, said", [
    (b'{"a": 1, "a": 2}', "a", "given twice"),
    (b'{"a": [1, {"b": null}]}', "a[1].b", "null is never a value"),
    (b'{"a": NaN}', "", "holds NaN"),
    (b'{"a": -Infinity}', "", "holds -Infinity"),
    (b'{"a": 1e400}', "a", "not a finite number"),
    (b'{"a": 9007199254740992}', "a", "outside"),
    (b'{"a": "\\ud800"}', "a", "lone surrogate"),
    (b'{"\\udc00": 1}', "\udc00", "lone surrogate"),
    (b"\xef\xbb\xbf{}", "", "byte order mark"),
    (b'{"a": "\xff"}', "", "not UTF-8"),
    (b'{"a": ', "", "not JSON"),
])
def test_read_json_refuses(text, place, said):
    with pytest.raises(ss.JsonError, match=said) as caught:
        ss.read_json(text, "doc.json")
    assert caught.value.where == "doc.json" and caught.value.place == place


def test_read_json_reads():
    assert ss.read_json('{"a": [1, true, "x", 1.5], "b": {}}', "doc.json") == {"a": [1, True, "x", 1.5], "b": {}}
    assert ss.read_json(b"9007199254740991", "doc.json") == 2**53 - 1
    with pytest.raises(TypeError):
        ss.read_json(1, "doc.json")  # type: ignore[arg-type]


def test_read_json_reads_null_when_asked():
    assert ss.read_json('{"a": null, "b": [null]}', "doc.json", null=True) == {"a": None, "b": [None]}
    with pytest.raises(ss.JsonError, match="given twice"):
        ss.read_json('{"a": null, "a": 1}', "doc.json", null=True)
    with pytest.raises(ss.JsonError, match="null is never a value"):
        ss.read_json('{"a": null}', "doc.json")


def test_a_document_with_a_key_twice_or_a_null_is_refused(tmp_path):
    np.save(tmp_path / "y.npy", np.arange(4.0))
    spec = ss.from_npy(tmp_path / "y.npy", id="run")
    spec.save(tmp_path / "run.ssrec")
    text = (tmp_path / "run.ssrec").read_text()
    (tmp_path / "twice.ssrec").write_text(text.replace('"kind": "recording"', '"kind": "recording", "kind": "recording"'))
    with pytest.raises(ss.JsonError, match="given twice"):
        ss.load(tmp_path / "twice.ssrec")
    (tmp_path / "null.ssrec").write_text(text.replace('"id": "run"', '"id": "run", "title": null'))
    with pytest.raises(ss.JsonError, match="title: null is never a value"):
        ss.load(tmp_path / "null.ssrec")


def test_ids_and_sha256_digests():
    assert ss.is_id("rig-2") and ss.is_id("a.b_c") and not ss.is_id(".x") and not ss.is_id("a b") and not ss.is_id(3)
    assert ss.is_sha256("0" * 64) and not ss.is_sha256("0" * 64 + "\n") and not ss.is_sha256("A" * 64)
    with pytest.raises(ss.SpecError, match="sha256"):
        ss.Block(1, "a" * 64 + "\n")


# --- writing ------------------------------------------------------------------------


def test_write_json_is_one_form_that_reads_back() -> None:
    value = {"b": [1, 2.0, 2.5, -0.0, 1e300, 0.1], "a": "é", "c": {"z": True, "y": False}}
    data = ss.write_json(value)
    assert data == ('{\n  "a": "é",\n  "b": [\n    1,\n    2,\n    2.5,\n    0,\n    1e+300,\n    0.1\n  ],\n'
                    '  "c": {\n    "y": false,\n    "z": true\n  }\n}\n').encode("utf-8")
    assert ss.read_json(data, "x") == {"b": [1, 2, 2.5, 0, 1e300, 0.1], "a": "é", "c": {"z": True, "y": False}}
    assert ss.write_json({"a": 2}) == ss.write_json({"a": 2.0})
    assert ss.write_json([2.0**60]) == b"[\n  1.152921504606847e+18\n]\n"  # beyond 2^53: a float


@pytest.mark.parametrize("value, error, message", [
    (None, ValueError, "null is never written"), ({"a": float("nan")}, ValueError, "at a is not a finite"),
    ([2**53], ValueError, "outside"), ("\ud800", ValueError, "lone surrogate"),
    ({1: 2}, TypeError, "keys are text"), ({"a": {1, 2}}, TypeError, "set at a is not JSON"),
])
def test_write_json_refuses_what_read_json_would(value, error, message) -> None:
    with pytest.raises(error, match=message):
        ss.write_json(value)
