"""Level 3: templates, scanning, following (doc sections 8 to 11)."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

import seriessource as ss

B = ss.BLOCK_ROWS


def _csv_template(folder, glob="run-*.csv", updates="append", drop=None, x="range", step="1", unit="N"):
    """A template of `v`: on an x range of milliseconds, each file's rows
    going on from the file before's; or (x="v") ordered along `v` itself."""
    columns = [ss.Column("v", "double", unit=unit)]
    arrays = {"v": ss.Csv(ss.FILE, "v")}
    if x == "range":
        columns.insert(0, ss.Column("time", "double", unit="ms"))
        arrays = {"time": ss.Range("0", step), **arrays}
        x = "time"
    return ss.RecordingSpecTemplate(
        files=ss.Glob(str(folder / glob)), updates=updates, drop=drop, id="rig",
        tables=[ss.TableTemplate("t", columns=columns, part=ss.Part(arrays=arrays), x=x)])


def _rows(spec):
    with spec.open() as recording:
        return np.concatenate([p.arrays["v"].read(0, p.row_count) for p in recording.tables["t"].parts()]
                              or [np.zeros(0)])


# --- incremental equals from scratch ----------------------------------------------


def test_growing_csv_in_steps_equals_one_scan(tmp_path):
    path = tmp_path / "run-1.csv"
    text = "v\n" + "".join(f"{i}\n" for i in range(2 * B + 1234))
    template = _csv_template(tmp_path)
    rng = np.random.default_rng(1)
    cuts = sorted(rng.integers(3, len(text), 12).tolist()) + [len(text)]
    spec, written = None, 0
    for cut in cuts:
        with open(path, "a") as out:          # cut anywhere: mid-header, mid-record
            out.write(text[written:cut])
        written = cut
        try:
            spec = template.scan(since=spec) if spec is not None else template.scan()
        except ss.SourceMissingError:
            raise
    assert spec.to_json() == template.scan().to_json()
    assert spec.tables[0].parts[0].row_count == 2 * B + 1234
    assert np.array_equal(_rows(spec), np.arange(2 * B + 1234.0))


def test_new_files_in_steps_equal_one_scan(tmp_path):
    template = _csv_template(tmp_path)
    spec = None
    for n in range(4):
        (tmp_path / f"run-{n}.csv").write_text("v\n" + "".join(f"{n * 10 + i}\n" for i in range(5)) + "99")
        spec = template.scan(since=spec) if spec else template.scan()
    # The last file's record without its line end is not a row yet; earlier ones are.
    assert [p.row_count for p in spec.tables[0].parts] == [6, 6, 6, 5]
    assert spec.to_json() == template.scan().to_json()


def test_raw_growth_least_row_count(tmp_path):
    x, y = tmp_path / "run-1.x", tmp_path / "run-1.y"
    template = ss.RecordingSpecTemplate(
        files=ss.Glob(str(tmp_path / "run-*.x")), updates="append", id="r",
        tables=[ss.TableTemplate("t", columns=[ss.Column("x", "double"), ss.Column("y", "double")],
                                 part=ss.Part(arrays={"x": ss.Raw(ss.FILE, "<f8"),
                                                 "y": ss.Raw(ss.FilePattern("{dir}/{stem}.y"), "<f8")}))])
    x.write_bytes(np.arange(5.0).tobytes())
    y.write_bytes(np.arange(4.0).tobytes() + b"\0\0")
    first = template.scan()
    assert first.tables[0].parts[0].row_count == 4      # the least of the two
    with open(x, "ab") as out:
        out.write(np.arange(5.0, B + 7).tobytes())
    with open(y, "r+b") as out:
        out.seek(32)
        out.write(np.arange(4.0, B + 7).tobytes())
    later = template.scan(since=first)
    assert later.tables[0].parts[0].row_count == B + 7
    assert later.to_json() == template.scan().to_json()


def test_logger_in_another_process(tmp_path):
    logger = tmp_path / "logger.py"
    logger.write_text(
        "import sys, time\n"
        "folder = sys.argv[1]\n"
        "for f in range(3):\n"
        "    with open(f'{folder}/run-{f}.csv', 'w') as out:\n"
        "        out.write('v\\n'); out.flush()\n"
        "        for i in range(40000):\n"
        "            out.write(f'{f * 100000 + i}\\n')\n"
        "            if i % 997 == 0: out.flush()\n")
    (tmp_path / "run-0.csv").write_text("")
    process = subprocess.Popen([sys.executable, str(logger), str(tmp_path)])
    template = _csv_template(tmp_path)
    spec = None
    try:
        while True:
            done = process.poll() is not None
            try:
                spec = template.scan(since=spec) if spec else template.scan()
            except ss.SourceMissingError:
                pass
            if done:
                break
    finally:
        process.wait()
    assert spec.to_json() == template.scan().to_json()
    assert [p.row_count for p in spec.tables[0].parts] == [40000] * 3


# --- following ------------------------------------------------------------------------


def test_follow_reads_each_row_once(tmp_path):
    path = tmp_path / "run-1.csv"
    path.write_text("v\n1\n2\n")
    template = _csv_template(tmp_path)
    state = tmp_path / "out.ssfollow"
    seen = []
    for more in ["3\n", "", "4\n5\n"]:
        with open(path, "a") as out:
            out.write(more)
        with template.follow(state) as new:
            seen.extend(_rows(new.spec).tolist())
    assert seen == [1, 2, 3, 4, 5]
    assert json.loads(state.read_text())["version"] == 3
    assert ss.load(state).to_json() == template.scan().to_json()


def test_follow_saves_nothing_when_the_block_raises(tmp_path):
    (tmp_path / "run-1.csv").write_text("v\n1\n")
    template = _csv_template(tmp_path)
    state = tmp_path / "out.ssfollow"
    with pytest.raises(RuntimeError):
        with template.follow(state):
            raise RuntimeError("the output failed")
    assert not state.exists()
    with template.follow(state) as new:
        assert new.reason == "first"


def test_follow_conflict(tmp_path):
    (tmp_path / "run-1.csv").write_text("v\n1\n")
    template = _csv_template(tmp_path)
    state = tmp_path / "out.ssfollow"
    with template.follow(state):
        pass
    with pytest.raises(ss.FollowerConflictError):
        with template.follow(state):
            obj = json.loads(state.read_text())
            obj["version"] = 7                  # another process saved meanwhile
            state.write_text(json.dumps(obj))


def test_follow_state_of_another_template(tmp_path):
    (tmp_path / "run-1.csv").write_text("v\n1\n")
    state = tmp_path / "out.ssfollow"
    with _csv_template(tmp_path).follow(state):
        pass
    other = _csv_template(tmp_path, step="2")
    with pytest.raises(ss.SpecError, match="another template"):
        with other.follow(state):
            pass
    with other.follow(state, from_scratch=True) as new:
        assert new.reason == "asked"


def test_unit_change_keeps_following(tmp_path):
    (tmp_path / "run-1.csv").write_text("v\n1\n")
    state = tmp_path / "out.ssfollow"
    with _csv_template(tmp_path, unit="N").follow(state):
        pass
    with _csv_template(tmp_path, unit="kN").follow(state) as new:
        assert new.reason is None and new.spec.tables[0].parts == ()


# --- files gone -----------------------------------------------------------------------


def _times_template(folder, drop="oldest"):
    return _csv_template(folder, drop=drop, x="v")


def test_drop_oldest_keeps_positions(tmp_path):
    for n in range(3):
        (tmp_path / f"run-{n}.csv").write_text("v\n" + "".join(f"{n * 10 + i}\n" for i in range(4)))
    template = _times_template(tmp_path)
    first = template.scan()
    (tmp_path / "run-0.csv").unlink()
    (tmp_path / "run-3.csv").write_text("v\n30\n31\n")
    later = template.scan(since=first)
    assert later.tables[0].first_position == 4
    new = later.after(first)
    with new.open() as recording:
        assert [p.positions for p in recording.tables["t"].parts()] == [(12, 14)]


def test_files_gone(tmp_path):
    for n in range(3):
        (tmp_path / f"run-{n}.csv").write_text(f"v\n{n}\n")
    first = _times_template(tmp_path).scan()
    (tmp_path / "run-1.csv").unlink()
    with pytest.raises(ss.SourceRewrittenError, match="only the oldest"):
        _times_template(tmp_path).scan(since=first)
    with pytest.raises(ss.SourceRewrittenError, match="drop"):
        _times_template(tmp_path, drop=None).scan(since=first)
    (tmp_path / "run-2.csv").unlink()
    with pytest.raises(ss.RowsLostError):
        _times_template(tmp_path).scan(since=first)


def test_drop_rules():
    with pytest.raises(ss.SpecError, match="x stored in the files"):
        _csv_template(__import__("pathlib").Path("/x"), drop="oldest")
    with pytest.raises(ss.SpecError, match="append"):
        _csv_template(__import__("pathlib").Path("/x"), updates="none", drop="oldest", x="v")


# --- globs, patterns and parts ----------------------------------------------------------


def test_glob_order_and_hidden(tmp_path):
    for name in ["run-10.csv", "run-9.csv", "run-2.csv", ".run-1.csv", "run-x.csv"]:
        (tmp_path / name).write_text("v\n1\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "run-1.csv").write_text("v\n1\n")
    names = [os.path.relpath(p, tmp_path) for p in ss.Glob(str(tmp_path / "**" / "run-*.csv")).match()]
    assert names == ["run-2.csv", "run-9.csv", "run-10.csv", "run-x.csv", "sub/run-1.csv"]
    with pytest.raises(ss.SourceMissingError):
        ss.Glob(str(tmp_path / "nothing-*.csv")).match()


def test_patterns():
    assert ss.FilePattern("{dir}/{stem}.status.csv").fill("/a/b/run-1.csv").path == "/a/b/run-1.status.csv"
    for bad in ["{stem}.csv", "status/{file}x{name}", "/abs/{file}"]:
        with pytest.raises(ss.SpecError):
            ss.FilePattern(bad)
    with pytest.raises(ss.SpecError, match="template"):
        ss.Csv(ss.FILE, "v").open()


def test_part_rules(tmp_path):
    def make(part):
        return ss.TableTemplate("t", columns=[ss.Column("v", "double")], part=part)
    with pytest.raises(ss.SpecError, match="ss.FILE"):
        make(ss.Part(arrays={"v": ss.Csv(ss.FilePattern("{dir}/{stem}.b"), "v")}))
    with pytest.raises(ss.SpecError, match="pattern"):
        make(ss.Part(arrays={"v": ss.Csv(tmp_path / "a.csv", "v")}))
    with pytest.raises(ss.SpecError, match="rowCount"):
        make(ss.Part(arrays={"v": ss.Csv(ss.FILE, "v")}, row_count=3))
    with pytest.raises(ss.SpecError, match="pattern"):
        ss.RecordingSpec("r", tables=[ss.Table("t", columns=[ss.Column("v", "double")],
                                        parts=[ss.Part(arrays={"v": ss.Csv(ss.FILE, "v")})])])


def test_since_of_another_template(tmp_path):
    (tmp_path / "run-1.csv").write_text("v\n1\n")
    spec = ss.from_csv(tmp_path / "run-1.csv", columns=["v"]).checked()
    with pytest.raises(ss.SpecError, match="not scanned from this template"):
        _csv_template(tmp_path).scan(since=spec)


def test_waiting_header_and_paired_file(tmp_path):
    (tmp_path / "run-1.csv").write_text("v")             # its header line not finished
    template = _csv_template(tmp_path)
    assert template.scan().tables[0].parts == ()
    (tmp_path / "run-2.csv").write_text("v\n1\n")       # a newer file: run-1 is finished, and broken
    with pytest.raises(ss.SourceChangedError, match="run-1.csv"):
        template.scan()


def test_none_and_replace(tmp_path):
    (tmp_path / "run-1.csv").write_text("v\n1\n")
    fixed = _csv_template(tmp_path, updates="none")
    first = fixed.scan()
    assert fixed.scan(since=first) == first
    (tmp_path / "run-2.csv").write_text("v\n1\n")
    with pytest.raises(ss.SourceChangedError, match="new"):
        fixed.scan(since=first)
    replacing = _csv_template(tmp_path, updates="replace")
    assert replacing.scan(since=first).to_json() == replacing.scan().to_json()


# --- identity, save, load and extensions ---------------------------------------------


def test_template_identity(tmp_path):
    a = _csv_template(tmp_path, unit="N")
    assert a.template_sha256() == _csv_template(tmp_path, unit="kN").template_sha256()
    assert a.template_sha256() != _csv_template(tmp_path, updates="replace").template_sha256()
    assert a.template_sha256() != _csv_template(tmp_path, glob="x-*.csv").template_sha256()


def test_template_save_load(tmp_path):
    template = _csv_template(tmp_path)
    template.save(tmp_path / "rig.sstemplate")
    loaded = ss.load_template(tmp_path / "rig.sstemplate")
    assert loaded.template_sha256() == template.template_sha256()
    assert json.loads((tmp_path / "rig.sstemplate").read_text())["files"] == {"kind": "glob", "glob": "run-*.csv"}


def test_extensions(tmp_path):
    (tmp_path / "run-1.csv").write_text("v\n1\n")
    template = _csv_template(tmp_path)
    spec = template.scan()
    for bad in ["a.json", "a.sstemplate"]:
        with pytest.raises(ss.SpecError, match=".ssrec"):
            spec.save(tmp_path / bad)
    with pytest.raises(ss.SpecError, match=".sstemplate"):
        template.save(tmp_path / "a.json")
    with pytest.raises(ss.SpecError, match=".ssfollow"):
        template.follow(tmp_path / "a.json")
    spec.save(tmp_path / "a.ssrec")
    os.rename(tmp_path / "a.ssrec", tmp_path / "a.sstemplate")
    with pytest.raises(ss.SpecError, match="holds a recording"):
        ss.load(tmp_path / "a.sstemplate")
    with pytest.raises(ss.SpecError, match="not a seriessource document"):
        ss.load(tmp_path / "a.json")
    template.save(tmp_path / "b.sstemplate")
    with pytest.raises(ss.SpecError, match="load_template"):
        ss.load(tmp_path / "b.sstemplate")
    spec.save(tmp_path / "c.ssrec")
    with pytest.raises(ss.SpecError, match="not a template"):
        ss.load_template(tmp_path / "c.ssrec")


# --- from the step-4 code review ----------------------------------------------------


def test_header_written_while_scanning(tmp_path, monkeypatch):
    from seriessource import growing
    path = tmp_path / "run-0.csv"
    path.write_text("")
    real = growing._header

    def header(spec, file, *args):
        with open(file, "a") as out:          # the logger writes as the scan starts
            out.write("v\n1\n")
        return real(spec, file, *args)
    monkeypatch.setattr(growing, "_header", header)
    assert _csv_template(tmp_path).scan().tables[0].parts[0].row_count == 1


def test_a_finished_file_may_not_change(tmp_path):
    (tmp_path / "run-0.csv").write_text("v\n1\n2\n3")    # its last record without a line end
    (tmp_path / "run-1.csv").write_text("v")             # a newer file, still starting
    template = _csv_template(tmp_path)
    first = template.scan()
    assert [p.row_count for p in first.tables[0].parts] == [3]
    (tmp_path / "run-1.csv").unlink()
    with open(tmp_path / "run-0.csv", "a") as out:       # gone again, and run-0 grows: "3" would become "34"
        out.write("4\n")
    with pytest.raises(ss.SourceRewrittenError, match="finished"):
        template.scan(since=first)
    (tmp_path / "run-0.csv").write_text("v\n1\n2\n3")
    with pytest.raises(ss.SourceRewrittenError, match="fewer"):
        template.scan(since=first)                       # read as open again, it would lose a row


def test_drop_a_file_of_no_rows(tmp_path):
    for n, text in enumerate(["v\n1\n2\n", "v\n", "v\n3\n"]):
        (tmp_path / f"run-{n}.csv").write_text(text)
    template = _times_template(tmp_path)
    first = template.scan()
    for n in range(2):
        (tmp_path / f"run-{n}.csv").unlink()
    (tmp_path / "run-3.csv").write_text("v\n4\n")
    later = template.scan(since=first)
    with later.after(first).open() as recording:
        assert [p.positions for p in recording.tables["t"].parts()] == [(3, 4)]


def test_bom_written_after_an_empty_scan(tmp_path):
    path = tmp_path / "run-0.csv"
    path.write_text("")
    template = ss.RecordingSpecTemplate(
        files=ss.Glob(str(tmp_path / "run-*.csv")), updates="append", id="r",
        tables=[ss.TableTemplate("t", columns=[ss.Column("v", "double")],
                                 part=ss.Part(arrays={"v": ss.Csv(ss.FILE, column_number=0,
                                                                   format=ss.CsvFormat(header=False))}))])
    first = template.scan()
    assert first.tables[0].parts == ()                    # waits: it may begin with a BOM
    path.write_bytes(b"\xef\xbb\xbf1\n2\n")
    assert template.scan(since=first).to_json() == template.scan().to_json()


def test_scan_checks_the_column(tmp_path):
    (tmp_path / "run-0.csv").write_text("w\n1\n")
    with pytest.raises(ss.SourceChangedError, match="no column 'v'"):
        _csv_template(tmp_path).scan()


def test_a_file_read_before_emptied(tmp_path):
    path = tmp_path / "run-0.csv"
    path.write_text("v\n1\n")
    template = _csv_template(tmp_path)
    first = template.scan()
    path.write_text("")
    with pytest.raises(ss.SourceRewrittenError):
        template.scan(since=first)


def test_fixed_file_has_the_parts_rows(tmp_path):
    np.save(tmp_path / "run-0.npy", np.arange(3.0))
    (tmp_path / "run-0.csv").write_text("v\n1\n2\n")
    template = ss.RecordingSpecTemplate(
        files=ss.Glob(str(tmp_path / "run-*.csv")), updates="append", id="r",
        tables=[ss.TableTemplate("t", columns=[ss.Column("v", "double"), ss.Column("w", "double")],
                                 part=ss.Part(arrays={"v": ss.Csv(ss.FILE, "v"),
                                                 "w": ss.Npy(ss.FilePattern("{dir}/{stem}.npy"))}))])
    with pytest.raises(ss.SourceChangedError, match="written whole"):
        template.scan()


def test_pattern_fills_in_one_pass():
    filled = ss.FilePattern("{dir}/{stem}.status").fill("/data/{stem}x/run-1.csv")
    assert filled.path == "/data/{stem}x/run-1.status"


# --- decided after the step-4 code review --------------------------------------------


def test_one_file_matched_twice(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "run-1.csv").write_text("v\n1\n")
    (tmp_path / "link").symlink_to(tmp_path / "a")
    with pytest.raises(ss.SpecError, match="twice"):
        ss.Glob(str(tmp_path / "*" / "run-*.csv")).match()


def test_replace_keeps_following_after_a_label_change(tmp_path):
    (tmp_path / "run-1.csv").write_text("v\n1\n")
    state = tmp_path / "out.ssfollow"
    with _csv_template(tmp_path, updates="replace", unit="N").follow(state):
        pass
    with _csv_template(tmp_path, updates="replace", unit="kN").follow(state) as new:
        assert new.reason is None
    with open(tmp_path / "run-1.csv", "a") as out:
        out.write("2\n")
    with _csv_template(tmp_path, updates="replace").follow(state) as new:
        assert new.reason == "replaced"


def test_since_checked_under_replace(tmp_path):
    (tmp_path / "run-1.csv").write_text("v\n1\n")
    spec = ss.from_csv(tmp_path / "run-1.csv", columns=["v"]).checked()
    with pytest.raises(ss.SpecError, match="not scanned from this template"):
        _csv_template(tmp_path, updates="replace").scan(since=spec)


def test_after_every_part_dropped(tmp_path):
    (tmp_path / "run-0.csv").write_text("v\n1\n2\n")
    (tmp_path / "run-1.csv").write_text("v\n5\n")
    first = _times_template(tmp_path).scan()
    last = ss.RecordingSpec("rig", tables=[ss.Table("t", columns=first.tables[0].columns, parts=first.tables[0].parts[1:], x="v",
                                             first_position=2)])
    previous = ss.RecordingSpec("rig", tables=[ss.Table("t", columns=first.tables[0].columns, parts=first.tables[0].parts[:1], x="v")])
    with pytest.raises(ss.RowsLostError):
        last.after(previous)
