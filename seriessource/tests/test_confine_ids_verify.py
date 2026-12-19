"""Path confinement, ids, markers and colours, status code checks, joins_previous,
verify() and signatures."""

import hashlib
import json
import os

import numpy as np
import pytest

import seriessource as ss

B = ss.BLOCK_ROWS


def _write(path, obj):
    path.write_text(json.dumps(obj))
    return path


def _doc(file, check=None):
    array = {"kind": "csv", "file": file, "column": "x"}
    if check is not None:
        array.update(check)
    return {"seriessource": 1, "kind": "recording", "id": "r",
            "tables": [{"name": "t", "columns": [{"name": "x", "dtype": "double"}],
                        "parts": [{"arrays": {"x": array}}]}]}


def _read(spec):
    with spec.open() as recording:
        part = next(recording.tables["t"].parts())
        return part.arrays["x"].read(0, part.row_count)


# --- C1: path confinement ---------------------------------------------------------


@pytest.mark.parametrize("path", ["/etc/passwd", "../x.csv", "a/../../x.csv", "//host/share/x.csv",
                                  "\\\\host\\share\\x.csv", "C:/x.csv", "file:x.csv", "a\\..\\..\\x.csv"])
def test_confined_load_refuses_paths_that_leave(tmp_path, path):
    doc = _write(tmp_path / "r.ssrec", _doc({"kind": "path", "path": path}))
    with pytest.raises(ss.SpecError):
        ss.load(doc, confine=True)


def test_confined_load_reads_paths_within(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "x.csv").write_text("x\n1\n2\n")
    doc = _write(tmp_path / "r.ssrec", _doc({"kind": "path", "path": "sub/../sub/./x.csv"}))
    spec = ss.load(doc, confine=True)
    assert _read(spec).tolist() == [1.0, 2.0]
    assert _read(spec.checked()).tolist() == [1.0, 2.0]          # confinement travels


def test_unconfined_load_is_as_before(tmp_path):
    (tmp_path / "x.csv").write_text("x\n1\n")
    doc = _write(tmp_path / "r.ssrec", _doc({"kind": "path", "path": str(tmp_path / "x.csv")}))
    assert _read(ss.load(doc)).tolist() == [1.0]


def test_confined_link_leading_out_is_refused_when_opened(tmp_path):
    outside = tmp_path / "outside"
    inside = tmp_path / "inside"
    outside.mkdir()
    inside.mkdir()
    (outside / "x.csv").write_text("x\n1\n")
    os.symlink(outside / "x.csv", inside / "x.csv")
    spec = ss.load(_write(inside / "r.ssrec", _doc({"kind": "path", "path": "x.csv"})), confine=True)
    with pytest.raises(ss.SpecError, match="outside"):
        _read(spec)
    with pytest.raises(ss.SpecError, match="outside"):
        spec.checked()
    with pytest.raises(ss.SpecError, match="outside"):
        spec.data_sha256()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_confined_fifo_is_refused_without_blocking(tmp_path):
    os.mkfifo(tmp_path / "x.csv")
    spec = ss.load(_write(tmp_path / "r.ssrec", _doc({"kind": "path", "path": "x.csv"})), confine=True)
    with pytest.raises(ss.SpecError, match="regular file"):
        _read(spec)


def test_confine_checked_lets_checked_arrays_name_any_file(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "docs").mkdir()
    csv = tmp_path / "data" / "x.csv"
    csv.write_text("x\n1\n2\n")
    checked = ss.Csv(csv, "x").checked().to_json()
    check = {"bytes": checked["bytes"], "check": checked["check"]}
    doc = _write(tmp_path / "docs" / "r.ssrec", _doc({"kind": "path", "path": "../data/x.csv"}, check))
    assert _read(ss.load(doc, confine="checked")).tolist() == [1.0, 2.0]
    with pytest.raises(ss.SpecError):
        ss.load(doc, confine=True)
    unchecked = _write(tmp_path / "docs" / "u.ssrec", _doc({"kind": "path", "path": "../data/x.csv"}))
    with pytest.raises(ss.SpecError):
        ss.load(unchecked, confine="checked")


def test_confine_takes_three_values(tmp_path):
    doc = _write(tmp_path / "r.ssrec", _doc({"kind": "path", "path": "x.csv"}))
    with pytest.raises(ss.SpecError, match="confine"):
        ss.load(doc, confine="yes")


def _template_doc(glob, pattern=None):
    arrays = {"x": {"kind": "csv", "file": {"kind": "pattern", "pattern": "{file}"}, "column": "x"}}
    columns = [{"name": "x", "dtype": "double"}]
    if pattern is not None:  # a second column, from a paired file
        arrays["y"] = {"kind": "csv", "file": {"kind": "pattern", "pattern": pattern}, "column": "x"}
        columns.append({"name": "y", "dtype": "double"})
    return {"seriessource": 1, "kind": "template", "files": {"kind": "glob", "glob": glob}, "id": "rig",
            "tables": [{"name": "t", "columns": columns,
                        "part": {"arrays": arrays}}]}


def test_confined_template(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "run-1.csv").write_text("x\n1\n")
    template = ss.load_template(_write(tmp_path / "t.sstemplate", _template_doc("logs/run-*.csv")), confine=True)
    assert _read(template.scan()).tolist() == [1.0]
    for glob in ("/tmp/run-*.csv", "../run-*.csv"):
        with pytest.raises(ss.SpecError):
            ss.load_template(_write(tmp_path / "t.sstemplate", _template_doc(glob)), confine=True)
    # A pattern that leads out is refused when its file is read.
    (tmp_path.parent / f"{tmp_path.name}-x.csv").write_text("x\n1\n")
    leaving = ss.load_template(_write(tmp_path / "t.sstemplate", _template_doc("logs/run-*.csv",
                                                                      f"{{dir}}/../../{tmp_path.name}-x.csv")),
                      confine=True)
    with pytest.raises(ss.SpecError, match="outside"):
        leaving.scan()


# --- C2: ids --------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["", ".", "..", "-x", "_x", ".x", "a b", "a/b", "é", "a\n", "x'y"])
def test_ids_are_refused(bad, tmp_path):
    with pytest.raises(ss.SpecError, match="id"):
        ss.RecordingSpec(bad, tables=[ss.Table("t", columns=[ss.Column("x", "double")])])
    with pytest.raises(ss.SpecError, match="id"):
        ss.RecordingSpecTemplate(bad, files=ss.Glob(str(tmp_path / "*.csv")), tables=[ss.TableTemplate("t", columns=[ss.Column("x", "double")], part=ss.Part({"x": ss.Csv(ss.FILE, "x")}))])


@pytest.mark.parametrize("good", ["r", "Rig-2", "trial_07.a", "0", "a..b"])
def test_ids_allowed(good):
    assert ss.RecordingSpec(good, tables=[ss.Table("t", columns=[ss.Column("x", "double")])]).id == good


def test_helpers_make_a_valid_default_id(tmp_path):
    path = tmp_path / " My trial (2).csv"
    path.write_text("x\n1\n")
    assert ss.from_csv(path).id == "My_trial_2_"
    odd = tmp_path / "---.csv"
    odd.write_text("x\n1\n")
    assert ss.from_csv(odd).id == "recording"


# --- C3: status codes -----------------------------------------------------------------


@pytest.mark.parametrize("marker", ["cross", "circle", "square", "triangle", "diamond", "none"])
def test_markers(marker):
    assert ss.StatusCode(1, "absent", label="x", marker=marker).marker == marker


@pytest.mark.parametrize("color", ["red", "DarkOrange", "rebeccapurple", "#00ff00", "#00FF0080"])
def test_colors(color):
    assert ss.StatusCode(1, "absent", label="x", color=color).color == color


@pytest.mark.parametrize("kwargs", [{"marker": "x"}, {"marker": "Cross"}, {"color": "#0f0"}, {"color": "reddish"},
                                    {"color": "#00ff00f"}])
def test_bad_markers_and_colors(kwargs):
    with pytest.raises(ss.SpecError):
        ss.StatusCode(1, "absent", label="x", **kwargs)


@pytest.mark.parametrize("meaning", ["valid", "skip"])
def test_only_absent_codes_are_drawn(meaning):
    with pytest.raises(ss.SpecError, match="absent"):
        ss.StatusCode(0, meaning, label="ok", color="green")
    with pytest.raises(ss.SpecError, match="absent"):
        ss.StatusCode(0, meaning, label="ok", marker="circle")


def test_css_colour_names_are_148():
    from seriessource.colors import CSS_COLORS

    assert len(CSS_COLORS) == 148


# --- C4: joins_previous ----------------------------------------------------------------


def _joins(tmp_path, xs, x_column=None, gap_over=None, t=None):
    """joins_previous of parts of x (a Range each, or None for stored `t`)."""
    np.save(tmp_path / "x.npy", np.arange(3.0))
    columns = [ss.Column("x", "double")]
    parts = []
    for n, x in enumerate(xs):
        arrays = {"x": ss.Npy(tmp_path / "x.npy")}
        if x_column is not None:
            if x is None:
                np.save(tmp_path / f"t{n}.npy", np.asarray(t[n], dtype=float))
                x = ss.Npy(tmp_path / f"t{n}.npy")
            arrays["t"] = x
        parts.append(ss.Part(arrays))
    if x_column is not None:
        columns.insert(0, x_column)
    spec = ss.RecordingSpec("r", tables=[ss.Table("t", columns=columns, parts=parts, x="t" if x_column else None, gap_over=gap_over)])
    with spec.open() as recording:
        return [p.joins_previous for p in recording.tables["t"].parts()]


def test_joins_previous_ranges(tmp_path):
    clock, start = ss.Column("t", "datetime"), "2026-12-18T09:00:00Z"
    assert _joins(tmp_path, [ss.Range(start, "1 s"), ss.Range(start, "1 s", start_row=3),
                             ss.Range(start, "1 s", start_row=7), ss.Range("2026-12-18T09:00:10Z", "1 s")], clock) == \
        [False, True, False, True]
    # Continuing exactly is the same step too.
    assert _joins(tmp_path, [ss.Range(start, "1 s"), ss.Range("2026-12-18T09:00:03Z", "2 s")], clock) == [False, False]
    assert _joins(tmp_path, [ss.Range("0", "2"), ss.Range("0", "2", start_row=3), ss.Range("0", "2", start_row=6)],
                  ss.Column("t", "integer")) == [False, True, True]
    # With gapOver, a part joins when its first x is within it of the last x before.
    assert _joins(tmp_path, [ss.Range(start, "1 s"), ss.Range("2026-12-18T09:00:04.5Z", "1.5 s"),
                             ss.Range("2026-12-18T09:00:30Z", "1 s")], clock, gap_over="3 s") == [False, True, False]


def test_joins_previous_stored(tmp_path):
    seconds = ss.Column("t", "double", unit="s")
    assert _joins(tmp_path, [None] * 3, seconds, t=[[0, 1, 2], [2, 3, 4], [10, 11, 12]]) == [False, True, True]
    assert _joins(tmp_path, [None] * 3, seconds, gap_over="5", t=[[0, 1, 2], [2, 3, 4], [10, 11, 12]]) == \
        [False, True, False]
    assert _joins(tmp_path, [ss.Range("0", "1"), None, ss.Range("4", "1")], seconds, t=[None, [3, 3, 3]]) == \
        [False, True, False]   # stored joins; a range after stored x does not, without gapOver
    assert _joins(tmp_path, [None, None]) == [False, True]   # no x: rows only


# --- C5: verify -----------------------------------------------------------------------


def test_verify_reads_every_block(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("x,y\n" + "".join(f"{i},{i}\n" for i in range(B + 10)))
    spec = ss.from_csv(path).checked()
    seen = []
    spec.verify(lambda done, total: seen.append((done, total)))
    assert seen[0] == (0, 2 * (B + 10)) and seen[-1] == (2 * (B + 10), 2 * (B + 10))
    data = path.read_bytes()
    path.write_bytes(data[:-2] + b"6\n")                     # an edit in the last block, same size
    with pytest.raises(ss.SourceChangedError, match="block 1"):
        spec.verify()


def test_verify_checks_values_too(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("t,x\n0,1\n2,1\n1,1\n")
    spec = ss.from_csv(path, x='t', columns=[ss.Column('t', 'double', unit='s')]).checked()
    with pytest.raises(ss.SourceChangedError, match="decrease"):
        spec.verify()


def test_verify_needs_checks(tmp_path):
    (tmp_path / "x.csv").write_text("x\n1\n")
    with pytest.raises(ss.SpecError, match="checked"):
        ss.from_csv(tmp_path / "x.csv").verify()


# --- C6: contentSha256 and signing ----------------------------------------------------


def test_content_sha256_leaves_out_where_files_are(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.csv").write_text("x\n1\n2\n")
    spec = ss.from_csv(tmp_path / "a" / "x.csv", id="r").checked()
    (tmp_path / "a" / "x.csv").rename(tmp_path / "y.csv")
    moved = ss.from_csv(tmp_path / "y.csv", id="r").checked()
    assert spec.content_sha256() == moved.content_sha256()
    data = (tmp_path / "y.csv").read_bytes()
    url = ss.Url("https://example.com/x.csv", hashlib.sha256(data).hexdigest(), len(data))
    remote = ss.RecordingSpec("r", tables=[ss.Table("t", columns=spec.tables[0].columns, parts=[ss.Part(
        {"x": ss.Csv(url, "x", byte_range=a.byte_range, check=a.check)}, row_count=2)
        for a in [spec.tables[0].parts[0].arrays["x"]]])])
    assert remote.content_sha256() == spec.content_sha256()
    # Anything else it says counts: a unit, a title, a signature does not.
    assert spec.content_sha256() != ss.from_csv(tmp_path / 'y.csv', id='r', columns=[ss.Column('x', 'double', unit='N')]).checked().content_sha256()
    signed = ss.RecordingSpec(spec.id, tables=spec.tables, signatures=[{"kind": "ed25519", "signature": "ab"}])
    assert signed.content_sha256() == spec.content_sha256()
    titled = ss.RecordingSpec(spec.id, tables=spec.tables, title="T")
    assert titled.content_sha256() != spec.content_sha256()


def test_signing_digest(tmp_path):
    (tmp_path / "x.csv").write_text("x\n1\n")
    spec = ss.from_csv(tmp_path / "x.csv").checked()
    expected = hashlib.sha256(b"seriessource-signature-v1\0" + bytes.fromhex(spec.content_sha256())).digest()
    assert spec.signing_digest() == expected and len(expected) == 32
    with pytest.raises(ss.SpecError, match="block checks"):
        ss.from_csv(tmp_path / "x.csv").signing_digest()
