"""Step 4b, A: bugs found by a full review of levels 1 to 3, each pinned."""

import json
import os
import sys

import h5py
import numpy as np
import pytest

import seriessource as ss
from seriessource import templates as templates_module

B = ss.BLOCK_ROWS


def _template(folder, array, glob, updates, index=None, columns=None, drop=None):
    return ss.RecordingSpecTemplate(
        files=ss.Glob(str(folder / glob)), updates=updates, drop=drop, id="rig",
        tables=[ss.TableTemplate("t", index or ss.RegularInt(), columns or [ss.Column("v", "double")],
                                 ss.Part(arrays=array))])


# --- A1: earlier .npy and HDF5 files that grew are noticed ------------------------


@pytest.mark.parametrize("updates, error", [("none", ss.SourceChangedError), ("append", ss.SourceRewrittenError)])
def test_npy_file_that_grew_is_noticed(tmp_path, updates, error):
    np.save(tmp_path / "run-1.npy", np.arange(5.0))
    np.save(tmp_path / "run-2.npy", np.arange(3.0))
    template = _template(tmp_path, {"v": ss.Npy(ss.FILE)}, "run-*.npy", updates)
    first = template.scan()
    np.save(tmp_path / "run-1.npy", np.arange(6.0))         # an earlier file, rewritten longer
    with pytest.raises(error, match="run-1.npy"):
        template.scan(since=first)


@pytest.mark.parametrize("updates, error", [("none", ss.SourceChangedError), ("append", ss.SourceRewrittenError)])
def test_hdf5_file_that_grew_is_noticed(tmp_path, updates, error):
    for name, rows in (("run-1.h5", 5), ("run-2.h5", 3)):
        with h5py.File(tmp_path / name, "w") as f:
            f["v"] = np.arange(float(rows))
    template = _template(tmp_path, {"v": ss.Hdf5(ss.FILE, "/v")}, "run-*.h5", updates)
    first = template.scan()
    with h5py.File(tmp_path / "run-1.h5", "w") as f:
        f["v"] = np.arange(7.0)
    with pytest.raises(error, match="run-1.h5"):
        template.scan(since=first)


def test_npy_files_that_did_not_grow_pass(tmp_path):
    np.save(tmp_path / "run-1.npy", np.arange(5.0))
    np.save(tmp_path / "run-2.npy", np.arange(3.0))
    template = _template(tmp_path, {"v": ss.Npy(ss.FILE)}, "run-*.npy", "none")
    first = template.scan()
    assert template.scan(since=first) == first


# --- A2: after() requires the same written selection ------------------------------


def _raw_spec(path, **selection):
    return ss.RecordingSpec("r", [ss.Table("t", ss.RegularInt(), [ss.Column("x", "double")],
                                           [ss.Part({"x": ss.Raw(path, "<f4", **selection)})])]).checked()


def test_after_refuses_a_raw_array_at_another_offset(tmp_path):
    path = tmp_path / "pairs.bin"
    pairs = np.zeros((10, 2), dtype="<f4")
    pairs[:, 0], pairs[:, 1] = np.arange(10), -np.arange(10)
    path.write_bytes(pairs.tobytes())
    previous = _raw_spec(path, offset=0, stride=8)
    spec = _raw_spec(path, offset=4, stride=8)              # another column of the same bytes
    with pytest.raises(ss.SourceRewrittenError, match="selection"):
        spec.after(previous)


def test_after_takes_a_left_out_offset_as_its_default(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(np.arange(10, dtype="<f4").tobytes())
    previous = _raw_spec(path)
    spec = _raw_spec(path, offset=0, stride=4)
    assert spec.after(previous).tables[0].parts == ()


# --- A3: dropping only empty files ----------------------------------------------


def test_follow_when_the_only_dropped_file_was_empty(tmp_path):
    (tmp_path / "run-1.csv").write_text("t,v\n")             # only its header
    (tmp_path / "run-2.csv").write_text("t,v\n1,10\n2,20\n")
    template = _template(tmp_path, {"t": ss.CsvColumn(ss.FILE, "t"), "v": ss.CsvColumn(ss.FILE, "v")},
                         "run-*.csv", "append", drop="oldest", index=ss.IrregularTime("t", unit="s"),
                         columns=[ss.Column("t", "double"), ss.Column("v", "double")])
    state = tmp_path / "out.ssfollow"
    with template.follow(state) as new:
        assert new.from_scratch
    (tmp_path / "run-1.csv").unlink()
    with template.follow(state) as new:
        assert not new.from_scratch
        assert new.spec.tables[0].parts == ()


# --- A4: errors that were not ss.Error ---------------------------------------------


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs file permissions")
def test_unreadable_csv_in_a_scan_is_a_seriessource_error(tmp_path):
    path = tmp_path / "run-1.csv"
    path.write_text("v\n1\n")
    path.chmod(0)
    try:
        with pytest.raises(ss.SourceMissingError):
            _template(tmp_path, {"v": ss.CsvColumn(ss.FILE, "v")}, "run-*.csv", "append").scan()
    finally:
        path.chmod(0o644)


def test_file_gone_between_walk_and_stat(tmp_path, monkeypatch):
    (tmp_path / "run-1.csv").write_text("v\n1\n")
    monkeypatch.setattr(templates_module, "_walk", lambda folder, segments: [str(tmp_path / "run-0.csv")])
    with pytest.raises(ss.SourceMissingError):
        ss.Glob(str(tmp_path / "run-*.csv")).match()


@pytest.mark.parametrize("file", [ss.Url("https://example.com/run-1.csv", "0" * 64, 10), ss.SELF])
def test_since_naming_a_url_or_self(tmp_path, file):
    (tmp_path / "run-1.csv").write_text("v\n1\n")
    template = _template(tmp_path, {"v": ss.CsvColumn(ss.FILE, "v")}, "run-*.csv", "append")
    scanned = template.scan()
    part = scanned.tables[0].parts[0]
    bad = ss.RecordingSpec("rig", [ss.Table("t", ss.RegularInt(), [ss.Column("v", "double")],
                                            [ss.Part({"v": ss.CsvColumn(file, "v")})])])
    with pytest.raises(ss.SpecError, match="not scanned from this template"):
        template.scan(since=bad)
    assert part.arrays["v"].file.path.endswith("run-1.csv")


def test_from_hdf5_without_h5py_is_a_seriessource_error(tmp_path, monkeypatch):
    with h5py.File(tmp_path / "x.h5", "w") as f:
        f["x"] = np.arange(3.0)
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(ss.Error, match="h5py"):
        ss.from_hdf5(tmp_path / "x.h5", "/x")


# --- A5: floats and invalid Unicode refused when made -----------------------------


def _small(**kwargs):
    return ss.RecordingSpec(kwargs.pop("id", "r"), [ss.Table("t", ss.RegularInt(), [ss.Column("x", "double")])],
                            **kwargs)


@pytest.mark.parametrize("field, value", [
    ("provenance", {"w": 1.5}), ("provenance", {"w": [1, {"x": 0.5}]}), ("signatures", [{"sig": 2.0}]),
    ("provenance", {"w": "\ud800"}), ("provenance", {"\udc00": "x"}), ("title", "a\ud800b"),
    ("provenance", {"w": object()})])
def test_floats_and_lone_surrogates_are_refused(field, value):
    with pytest.raises(ss.SpecError):
        _small(**{field: value})


def test_lone_surrogates_in_names_are_refused(tmp_path):
    with pytest.raises(ss.SpecError):
        ss.Column("x\ud800", "double")
    with pytest.raises(ss.SpecError):
        ss.StatusCode(0, "valid", label="\udfff")
    with pytest.raises(ss.SpecError):
        ss.CsvColumn(tmp_path / "x.csv", "\ud800")
    with pytest.raises(ss.SpecError):
        ss.Hdf5(tmp_path / "x.h5", "/x", field="\ud800")


def test_load_refuses_floats(tmp_path):
    spec = _small()
    obj = spec.to_json()
    obj["provenance"] = {"weight": 1.5}
    path = tmp_path / "r.ssrec"
    path.write_text(json.dumps(obj))
    with pytest.raises(ss.SpecError, match="float"):
        ss.load(path)
    obj["provenance"] = {"weight": "\ud800"}
    path.write_text(json.dumps(obj))
    with pytest.raises(ss.SpecError, match="Unicode"):
        ss.load(path)


# --- A6: a headerless CSV's field count is always the file's first record's -------


def test_headerless_field_count_from_the_files_first_record(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("1,2\n" * B + "3,4,5\n" * 10)            # block 1 has another number of cells
    fmt = ss.CsvFormat(header=False)
    full = ss.CsvColumn(path, column_number=0, format=fmt).checked()
    check = full.check
    start = check.blocks[0].end
    increment = ss.CsvColumn(path, column_number=0, format=fmt, byte_range=(start, full.byte_range[1]),
                             check=ss.CsvCheck(1, start, check.header, check.blocks[1:]))
    for spec, rows in ((full, (B, B + 10)), (increment, (0, 10))):
        with spec.open("double") as reader:
            with pytest.raises(ss.SourceChangedError, match="3 cells, not the 2"):
                reader.read_range(*rows)


# --- A7: updates="none" takes up corrected descriptions ---------------------------


def test_none_takes_up_a_corrected_unit_and_title(tmp_path):
    (tmp_path / "run-1.csv").write_text("v\n1\n")

    def template(unit, title):
        return ss.RecordingSpecTemplate(
            files=ss.Glob(str(tmp_path / "run-*.csv")), id="rig", title=title,
            tables=[ss.TableTemplate("t", ss.RegularInt(), [ss.Column("v", "double", unit=unit)],
                                     ss.Part(arrays={"v": ss.CsvColumn(ss.FILE, "v")}))])

    first = template("N", "old").scan()
    again = template("kN", "new").scan(since=first)
    assert again.title == "new" and again.tables[0].columns["v"].unit == "kN"
    assert again.tables[0].parts == first.tables[0].parts


# --- A8: indexes write no defaults they filled in -----------------------------------


def test_regular_number_indexes_write_only_what_was_set():
    assert ss.RegularInt().to_json() == {"kind": "regularInt"}
    assert ss.RegularFloat(step="0.5").to_json() == {"kind": "regularFloat", "step": "0.5"}
    assert ss.RegularInt(start=0, step=1).to_json() == {"kind": "regularInt", "start": 0, "step": 1}


def test_left_out_and_default_indexes_have_one_identity(tmp_path):
    np.save(tmp_path / "x.npy", np.arange(3.0))

    def spec(index):
        return ss.RecordingSpec("r", [ss.Table("t", index, [ss.Column("x", "double")],
                                               [ss.Part({"x": ss.Npy(tmp_path / "x.npy")})])]).checked()

    assert spec(ss.RegularInt()).identity() == spec(ss.RegularInt(start=0, step=1)).identity()
    assert spec(ss.RegularFloat(step="1")).identity() == spec(ss.RegularFloat(start="0", step="1")).identity()

    def template(index):
        return ss.RecordingSpecTemplate(ss.Glob(str(tmp_path / "*.npy")), [ss.TableTemplate(
            "t", index, [ss.Column("x", "double")], ss.Part({"x": ss.Npy(ss.FILE)}))], id="r")

    assert template(ss.RegularInt()).identity() == template(ss.RegularInt(start=0, step=1)).identity()
    assert template(ss.RegularFloat(step="1")).identity() == template(ss.RegularFloat(start="0", step="1")).identity()
    with ss.RecordingSpec("r", [ss.Table("t", ss.RegularInt(step=2), [ss.Column("x", "double")],
                                         [ss.Part({"x": ss.Npy(tmp_path / "x.npy")})])]).open() as recording:
        index = next(recording.table("t").parts()).index
        assert (index.first, index.step) == (0, 2)


# --- A9: level 1 refuses HDF5 enums ---------------------------------------------------


def test_level_one_refuses_an_hdf5_enum(tmp_path):
    with h5py.File(tmp_path / "e.h5", "w") as f:
        f.create_dataset("state", data=np.array([0, 1, 1], dtype="i1"),
                         dtype=h5py.enum_dtype({"idle": 0, "run": 1}, basetype="i1"))
    with pytest.raises(ss.SourceChangedError, match="enum"):
        ss.Hdf5(tmp_path / "e.h5", "/state").open()


# --- A10: an incomplete header says what is true -------------------------------------


@pytest.mark.parametrize("updates", ["none", "replace"])
def test_incomplete_header_message_in_every_mode(tmp_path, updates):
    (tmp_path / "run-1.csv").write_text("v")
    with pytest.raises(ss.SourceChangedError) as raised:
        _template(tmp_path, {"v": ss.CsvColumn(ss.FILE, "v")}, "run-*.csv", updates).scan()
    assert "newer file" not in str(raised.value) and "read as finished" in str(raised.value)
