"""Level 2: RecordingSpec (doc/seriessource.md, section 7)."""

import dataclasses
import json
import os
import shutil
from fractions import Fraction

import h5py
import numpy as np
import pytest

import seriessource as ss


def _npy(path, values):
    np.save(path, np.asarray(values))
    return ss.Npy(path)


def _table(name="t", index=None, columns=None, parts=(), **kw):
    return ss.Table(name, index or ss.RegularTime(step="1 ms"), columns or [ss.Column("x", "double")], parts, **kw)


def _spec(*tables, codes=None):
    return ss.RecordingSpec("r", tables or [_table()], status_codes=codes)


def _read(spec, column):
    with spec.open() as recording:
        return [part.arrays[column].read_range(0, part.row_count) for part in recording.table_of(column).parts()]


# --- what is checked when a spec is made ------------------------------------------


def test_every_column_has_an_array_in_every_part(tmp_path):
    x = _npy(tmp_path / "x.npy", [1.0])
    with pytest.raises(ss.SpecError, match="no array for 'y'"):
        _table(columns=[ss.Column("x", "double"), ss.Column("y", "double")], parts=[ss.Part({"x": x})])
    with pytest.raises(ss.SpecError, match="'z' is not a column"):
        _table(parts=[ss.Part({"x": x, "z": x})])


def test_status_needs_codes_and_a_data_column(tmp_path):
    x = _npy(tmp_path / "x.npy", [1.0])
    s = _npy(tmp_path / "s.npy", [0])
    with pytest.raises(ss.SpecError, match="status_codes"):
        _spec(_table(parts=[ss.Part({"x": x}, status={"x": s})]))
    with pytest.raises(ss.SpecError, match="not a column"):
        _table(parts=[ss.Part({"x": x}, status={"y": s})])
    _spec(_table(parts=[ss.Part({"x": x}, status={"x": s})]), codes=ss.VALID_INVALID)


def test_status_codes_rules():
    with pytest.raises(ss.SpecError, match="label"):
        ss.StatusCode(0, "valid")
    with pytest.raises(ss.SpecError, match="meaning"):
        ss.StatusCode(0, "fine", label="ok")
    with pytest.raises(ss.SpecError, match="one number"):
        _spec(codes=[ss.StatusCode(0, "valid", label="a"), ss.StatusCode(0, "absent", label="b")])
    with pytest.raises(ss.SpecError, match="at most 30"):
        _spec(codes=[ss.StatusCode(i, "absent", label=str(i)) for i in range(31)])


def test_column_names_are_unique_across_the_recording(tmp_path):
    with pytest.raises(ss.SpecError, match="unique across a recording"):
        _spec(_table("a"), _table("b"))


def test_index_column_rules():
    cols = [ss.Column("t", "double"), ss.Column("x", "double")]
    _table(index=ss.IrregularTime(column="t", unit="s"), columns=cols)
    with pytest.raises(ss.SpecError, match="dtype is datetime"):
        _table(index=ss.IrregularTime(column="t"), columns=cols)
    with pytest.raises(ss.SpecError, match="nullable"):
        _table(index=ss.IrregularTime(column="t", unit="s"),
               columns=[ss.Column("t", "double", nullable=True), ss.Column("x", "double")])
    with pytest.raises(ss.SpecError, match="not one of its columns"):
        _table(index=ss.IrregularTime(column="q", unit="s"), columns=cols)
    with pytest.raises(ss.SpecError, match="calendarPeriod"):
        _table(index=ss.IrregularCalendar(column="t"), columns=cols)
    _table(index=ss.IrregularArray(column="t"), columns=[ss.Column("t", "text"), ss.Column("x", "double")])


def test_parts_place_themselves(tmp_path):
    x = _npy(tmp_path / "x.npy", [1.0])
    with pytest.raises(ss.SpecError, match="no start or startRow"):
        _table(index=ss.IrregularArray(column="x"), parts=[ss.Part({"x": x}, start_row=3)])
    with pytest.raises(ss.SpecError, match="same kind of time"):
        _table(index=ss.RegularTime(start="2026-01-01T00:00:00Z", step="1 s"), parts=[ss.Part({"x": x}, start="5 s")])
    with pytest.raises(ss.SpecError, match="startRow is a whole number from 0"):
        _table(parts=[ss.Part({"x": x}, start_row=-1)])


def test_overlap_found_when_counts_are_given(tmp_path):
    x = _npy(tmp_path / "x.npy", np.zeros(10))
    with pytest.raises(ss.SpecError, match="overlap"):
        _table(parts=[ss.Part({"x": x}, row_count=10), ss.Part({"x": x}, row_count=10, start_row=9)])
    _table(parts=[ss.Part({"x": x}, row_count=10), ss.Part({"x": x}, row_count=10, start_row=10)])


def test_overlap_found_when_read(tmp_path):
    x = _npy(tmp_path / "x.npy", np.zeros(10))
    spec = _spec(_table(parts=[ss.Part({"x": x}), ss.Part({"x": x}, start_row=5)]))
    with spec.open() as recording, pytest.raises(ss.SourceChangedError, match="overlap"):
        list(recording.table_of("x").parts())


def test_extent_and_row_count_must_agree(tmp_path):
    x = ss.Npy(_npy(tmp_path / "x.npy", np.zeros(10)).file, rows=(0, 4))
    with pytest.raises(ss.SpecError, match="row counts differ"):
        _table(parts=[ss.Part({"x": x}, row_count=5)])


def test_categories():
    with pytest.raises(ss.SpecError, match="dtype is category"):
        ss.Column("s", "integer", categories={0: "a"})
    with pytest.raises(ss.SpecError, match="one label"):
        ss.Column("s", "category", categories={0: "a", 1: "a"})
    column = ss.Column("s", "category", categories={3: "b", 0: "a"})
    assert list(column.categories) == [3, 0]  # the order shown


# --- reading -------------------------------------------------------------------------


def test_opening_opens_no_file(tmp_path):
    x = ss.Npy(tmp_path / "missing.npy")
    spec = _spec(_table(parts=[ss.Part({"x": x}, row_count=3)]))
    with spec.open() as recording:
        (part,) = recording.table_of("x").parts()
        assert part.positions == (0, 3)
        with pytest.raises(ss.SourceMissingError):
            part.arrays["x"]


def test_positions_times_and_counts(tmp_path):
    a = _npy(tmp_path / "a.npy", np.arange(4.0))
    b = _npy(tmp_path / "b.npy", np.arange(3.0))
    spec = _spec(_table(index=ss.RegularTime(start="2026-12-18T09:00:00Z", step="1 ms"),
                        parts=[ss.Part({"x": a}), ss.Part({"x": b}, start_row=4)], first_position=10))
    with spec.open() as recording:
        parts = list(recording.table_of("x").parts())
    assert [p.positions for p in parts] == [(10, 14), (14, 17)]
    assert parts[1].index.first - parts[0].index.first == Fraction(4, 1000)
    assert parts[1].index.clock is True


def test_array_count_must_match_the_part(tmp_path):
    x = _npy(tmp_path / "x.npy", np.zeros(3))
    spec = _spec(_table(parts=[ss.Part({"x": x}, row_count=4)]))
    with spec.open() as recording:
        (part,) = recording.table_of("x").parts()
        with pytest.raises(ss.SourceChangedError, match="3 rows, but its part has 4"):
            part.arrays["x"]


def test_values_are_the_column_type(tmp_path):
    x = _npy(tmp_path / "x.npy", np.arange(3, dtype=np.float32))
    assert _read(_spec(_table(parts=[ss.Part({"x": x})])), "x")[0].dtype == np.float64


def test_category_and_status_codes_checked_when_read(tmp_path):
    s = _npy(tmp_path / "s.npy", np.array([0, 3, 9], dtype=np.int8))
    st = _npy(tmp_path / "st.npy", np.array([0, 1, 2], dtype=np.int8))
    spec = _spec(_table(columns=[ss.Column("s", "category", categories={0: "a", 3: "b"})],
                        parts=[ss.Part({"s": s}, status={"s": st})]), codes=ss.VALID_INVALID)
    with spec.open() as recording:
        (part,) = recording.table_of("s").parts()
        assert part.arrays["s"].read_range(0, 2).tolist() == [0, 3]
        with pytest.raises(ss.SourceChangedError, match="row 2: category code 9"):
            part.arrays["s"].read_range(0, 3)
        with pytest.raises(ss.SourceChangedError, match="row 2: status code 2 is not declared"):
            part.status["s"].read_range(0, 3)


def _irregular(tmp_path, *parts, unit="s", starts=None):
    specs = []
    for n, values in enumerate(parts):
        t = _npy(tmp_path / f"t{n}.npy", np.asarray(values, dtype=float))
        x = _npy(tmp_path / f"x{n}.npy", np.zeros(len(values)))
        specs.append(ss.Part({"t": t, "x": x}, start=None if starts is None else starts[n]))
    return _spec(_table(index=ss.IrregularTime(column="t", unit=unit),
                        columns=[ss.Column("t", "double"), ss.Column("x", "double")], parts=specs))


def test_irregular_times_may_not_decrease(tmp_path):
    spec = _irregular(tmp_path, [0, 1, 1, 0.5])
    with spec.open() as recording:
        (part,) = recording.table_of("t").parts()
        # The whole block is checked, whichever rows are read (found in review:
        # point reads could otherwise miss a decrease between them).
        with pytest.raises(ss.SourceChangedError, match="row 3"):
            part.arrays["t"].read_range(0, 1)
    assert _read(_irregular(tmp_path, [0, 1, 1, 2]), "t")[0].tolist() == [0, 1, 1, 2]  # equal is fine


def test_irregular_times_across_parts(tmp_path):
    spec = _irregular(tmp_path, [0, 5], [4, 6])
    with spec.open() as recording:
        parts = list(recording.table_of("t").parts())
        with pytest.raises(ss.SourceChangedError, match="first row"):
            parts[1].arrays["t"].read_range(0, 2)
    # Trials each counting from 0, each with its own start, are in order.
    ok = _irregular(tmp_path, [0, 5], [0, 1], starts=["0 s", "10 s"])
    assert [v.tolist() for v in _read(ok, "t")] == [[0, 5], [0, 1]]


def test_index_column_has_no_nan(tmp_path):
    spec = _irregular(tmp_path, [0, np.nan])
    with spec.open() as recording, pytest.raises(ss.SourceChangedError, match="not a time"):
        next(recording.table_of("t").parts()).arrays["t"].read_range(0, 2)


def test_calendar_columns(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("month,v\n2024-01,1\n2024-03,2\n2024-02,3\n")
    spec = ss.from_csv(path, time="month", types={"month": "calendarPeriod"})
    with spec.open() as recording:
        source = next(recording.table_of("v").parts()).arrays["month"]
        with pytest.raises(ss.SourceChangedError, match="row 2"):
            source.read_strings(0, 1)
    path.write_text("day,v\n2024-01-01,1\n2024-02-03,2\n")
    spec = ss.from_csv(path, time="day", unit="month", types={"day": "date"})
    with spec.open() as recording, pytest.raises(ss.SourceChangedError, match="first day of a month"):
        next(recording.table_of("v").parts()).arrays["day"].read_range(0, 2)


def test_closing_closes_every_reader(tmp_path):
    x = _npy(tmp_path / "x.npy", [1.0])
    recording = _spec(_table(parts=[ss.Part({"x": x})])).open()
    source = next(recording.table_of("x").parts()).arrays["x"]
    recording.close()
    with pytest.raises(ss.Error, match="closed"):
        source.read_range(0, 1)


# --- JSON, sameAs, save and load ----------------------------------------------------


def _csv_spec(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("t,x,ok\n0,1.5,0\n1,2.5,1\n")
    return ss.from_csv(path, time="t", unit="s", status={"x": "ok"})


def test_checked_hashes_a_csv_once_and_writes_same_as(tmp_path):
    spec = _csv_spec(tmp_path).checked()
    part = spec.tables[0].parts[0]
    assert part.row_count == 2
    assert part.arrays["t"].check is part.arrays["x"].check is part.status["x"].check
    obj = spec.to_json(base=tmp_path)
    arrays = obj["tables"][0]["parts"][0]
    assert arrays["arrays"]["t"]["check"]["kind"] == "blocks"
    assert arrays["arrays"]["x"]["check"] == {"kind": "sameAs", "column": "t"}
    assert arrays["status"]["x"]["check"] == {"kind": "sameAs", "column": "t"}
    again = ss.RecordingSpec.from_json(json.loads(json.dumps(obj)), base=tmp_path)
    assert again == spec


def test_same_as_rules(tmp_path):
    obj = _csv_spec(tmp_path).checked().to_json(base=tmp_path)
    arrays = obj["tables"][0]["parts"][0]["arrays"]
    repeated = json.loads(json.dumps(obj))
    repeated["tables"][0]["parts"][0]["arrays"]["x"]["check"] = arrays["t"]["check"]
    with pytest.raises(ss.SpecError, match="write it as sameAs"):
        ss.RecordingSpec.from_json(repeated, base=tmp_path)
    chained = json.loads(json.dumps(obj))
    chained["tables"][0]["parts"][0]["status"]["x"]["check"] = {"kind": "sameAs", "column": "x"}
    with pytest.raises(ss.SpecError, match="no chains"):
        ss.RecordingSpec.from_json(chained, base=tmp_path)
    mixed = _csv_spec(tmp_path).checked()
    part = mixed.tables[0].parts[0]
    with pytest.raises(ss.SpecError, match="must all be checked, or none"):
        _spec(ss.Table("t", mixed.tables[0].index, mixed.tables[0].columns, [ss.Part(
            {**part.arrays, "x": ss.CsvColumn(tmp_path / "a.csv", "x")}, status=part.status)]), codes=ss.VALID_INVALID)


def test_same_as_a_status_array(tmp_path):
    """A file of status codes alone: sameAs names a status array."""
    (tmp_path / "s.csv").write_text("a,b\n0,0\n1,0\n")
    x = _npy(tmp_path / "x.npy", [1.0, 2.0])
    y = _npy(tmp_path / "y.npy", [1.0, 2.0])
    spec = _spec(_table(columns=[ss.Column("x", "double"), ss.Column("y", "double")], parts=[ss.Part(
        {"x": x, "y": y}, status={"x": ss.CsvColumn(tmp_path / "s.csv", "a"),
                                  "y": ss.CsvColumn(tmp_path / "s.csv", "b")})]), codes=ss.VALID_INVALID).checked()
    obj = spec.to_json(base=tmp_path)
    assert obj["tables"][0]["parts"][0]["status"]["y"]["check"] == {"kind": "sameAs", "status": "x"}
    assert ss.RecordingSpec.from_json(obj, base=tmp_path) == spec


def test_save_and_load(tmp_path):
    spec = _csv_spec(tmp_path).checked()
    spec.save(tmp_path / "a.ssrec")
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []
    text = (tmp_path / "a.ssrec").read_text()
    assert '"path": "a.csv"' in text
    loaded = ss.load(tmp_path / "a.ssrec")
    assert loaded == spec and loaded.content_sha256() == spec.content_sha256()


def test_json_rules(tmp_path):
    obj = _csv_spec(tmp_path).to_json()
    with pytest.raises(ss.SpecError, match="seriessource 1"):
        ss.RecordingSpec.from_json({**obj, "seriessource": 2})
    with pytest.raises(ss.SpecError, match="no field"):
        ss.RecordingSpec.from_json({**obj, "extra": 1})
    with pytest.raises(ss.SpecError, match="2\\^53"):
        ss.RecordingSpec.from_json({**obj, "tables": [{**obj["tables"][0], "firstPosition": 2**53}]})


# --- identity ------------------------------------------------------------------------


def test_identity_follows_values_not_places(tmp_path):
    (tmp_path / "a").mkdir()
    _npy(tmp_path / "a" / "x.npy", np.arange(5.0))
    spec = ss.from_npy(tmp_path / "a" / "x.npy", step="1 ms", units={"x": "mm"}).checked()
    spec.save(tmp_path / "a" / "r.ssrec")
    shutil.move(tmp_path / "a", tmp_path / "b")
    moved = ss.load(tmp_path / "b" / "r.ssrec")
    assert moved.identity() == spec.identity()
    relabelled = ss.from_npy(tmp_path / "b" / "x.npy", step="1 ms", units={"x": "m"}, id="other").checked()
    assert relabelled.identity() == spec.identity()
    assert ss.from_npy(tmp_path / "b" / "x.npy", step="2 ms").checked().identity() != spec.identity()
    assert ss.from_npy(tmp_path / "b" / "x.npy", step="1 ms", types={"x": "integer"}) \
        .tables[0].columns[0].dtype == "integer"


def test_identity_of_a_part_is_its_first_time(tmp_path):
    x = _npy(tmp_path / "x.npy", np.arange(3.0)).checked()
    one = _spec(_table(index=ss.RegularTime(start="2026-12-18T09:00:01Z", step="1 ms"), parts=[ss.Part({"x": x})]))
    two = _spec(_table(index=ss.RegularTime(start="2026-12-18T09:00:00Z", step="1 ms"),
                       parts=[ss.Part({"x": x}, start_row=1000)]))
    assert one.identity() == two.identity()
    assert one.identity_json()["tables"][0]["parts"][0]["first"] == {"moment": "1797584401"}


def test_identity_leaves_out_what_changes_no_value(tmp_path):
    x = _npy(tmp_path / "x.npy", np.arange(3.0)).checked()

    def spec(**column):
        return _spec(_table(columns=[ss.Column("x", "double", **column)], parts=[ss.Part({"x": x}, row_count=3)]))

    assert spec().identity() == spec(nullable=True, label="X", unit="N", description="d").identity()


# --- renamed and helpers --------------------------------------------------------------


def test_renamed(tmp_path):
    spec = _csv_spec(tmp_path).renamed({"t": "time", "x": "force"})
    table = spec.tables[0]
    assert table.columns.names() == ["time", "force"] and table.index.column == "time"
    assert list(table.parts[0].status) == ["force"]
    with pytest.raises(ss.SpecError, match="no column"):
        spec.renamed({"q": "r"})
    with pytest.raises(ss.SpecError, match="twice"):
        spec.renamed({"time": "force"})


def test_from_hdf5(tmp_path):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f["a/x"] = np.arange(3, dtype=np.uint16)
        f["b/x"] = np.arange(3.0)
        f["e"] = np.array([0, 1], dtype=h5py.enum_dtype({"a": 0, "b": 1}, basetype="i1"))
        f["h"] = np.arange(3, dtype=np.float16)
    with pytest.raises(ss.SpecError, match="give a map"):
        ss.from_hdf5(path, ["/a/x", "/b/x"])
    spec = ss.from_hdf5(path, {"u": "/a/x", "f": "/b/x"})
    assert [(c.name, c.dtype) for c in spec.tables[0].columns] == [("u", "natural"), ("f", "double")]
    assert isinstance(spec.tables[0].index, ss.NoIndex) and spec.id == "a"
    with pytest.raises(ss.SpecError, match="enum"):
        ss.from_hdf5(path, "/e")
    with pytest.raises(ss.SpecError, match="float16"):
        ss.from_hdf5(path, "/h")
    with pytest.raises(ss.SpecError, match="not both"):
        ss.from_hdf5(path, "/b/x", step="1 s", time="x")


def test_from_csv_reads_only_the_header(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("t,x\n0,oops\n")
    spec = ss.from_csv(path, time="t", unit="s")
    assert [(c.name, c.dtype) for c in spec.tables[0].columns] == [("t", "double"), ("x", "double")]
    with pytest.raises(ss.SpecError, match="codes="):
        ss.from_csv(path, codes=ss.VALID_INVALID)
    with pytest.raises(ss.SpecError, match="not a column"):
        ss.from_csv(path, types={"q": "text"})
    assert isinstance(ss.from_csv(path, time="t").tables[0].index, ss.IrregularTime)  # date-times


# --- after ---------------------------------------------------------------------------


def _log(path, rows):
    path.write_text("t,x\n" + "".join(f"{i},{i * 0.5}\n" for i in rows))
    return ss.from_csv(path, time="t", unit="s").checked()


def test_after_gives_the_new_rows(tmp_path):
    path = tmp_path / "log.csv"
    before = _log(path, range(100_000))
    now = _log(path, range(150_000))
    new = now.after(before)
    with new.open() as recording:
        (part,) = recording.table_of("x").parts()
        assert part.positions == (100_000, 150_000)
        assert part.arrays["t"].read_range(0, 2).tolist() == [100_000, 100_001]
    assert now.after(now).tables[0].parts == ()  # nothing new
    assert now.after(now).tables[0].first_position == 150_000


def test_after_checks_the_order_where_the_increment_begins(tmp_path):
    path = tmp_path / "log.csv"
    before = _log(path, range(10))
    with open(path, "a") as out:
        out.write("3,1\n")
    now = ss.from_csv(path, time="t", unit="s").checked()
    with pytest.raises(ss.SourceChangedError, match="decrease"):
        now.after(before)


def test_after_refuses_rewritten_rows(tmp_path):
    path = tmp_path / "log.csv"
    before = _log(path, range(10))
    text = path.read_text().replace("\n3,1.5\n", "\n3,9.5\n")
    path.write_text(text + "10,5.0\n")
    with pytest.raises(ss.SourceRewrittenError):
        ss.from_csv(path, time="t", unit="s").checked().after(before)


def test_after_needs_checks(tmp_path):
    path = tmp_path / "log.csv"
    before = _log(path, range(3))
    with pytest.raises(ss.SpecError, match="checked"):
        ss.from_csv(path, time="t", unit="s").after(before)


def test_after_binary_trims_the_check(tmp_path):
    path = tmp_path / "x.npy"
    before = ss.from_npy(_npy(path, np.arange(100_000.0)).file.path, step="1 ms").checked()
    np.save(path, np.arange(200_000.0))
    new = ss.from_npy(path, step="1 ms").checked().after(before)
    array = new.tables[0].parts[0].arrays["x"]
    assert array.rows == (100_000, 200_000) and array.check.first_block == 1
    assert new.tables[0].parts[0].start_row == 100_000
    assert _read(new, "x")[0][:2].tolist() == [100_000.0, 100_001.0]



def test_a_part_reads_each_csv_once(tmp_path, monkeypatch):
    import seriessource.csvarrays as module
    path = tmp_path / "w.csv"
    path.write_text("t,a,b,ok\n" + "".join(f"{i},{i},{i * 2},0\n" for i in range(100_000)))
    spec = ss.from_csv(path, time="t", unit="s", status={"b": "ok"})
    for checked in (False, True):
        calls = []
        read = module._CsvCore._read_block
        monkeypatch.setattr(module._CsvCore, "_read_block", lambda self, *a: (calls.append(a[0]), read(self, *a))[1])
        with (spec.checked() if checked else spec).open() as recording:
            (part,) = recording.table_of("a").parts()
            for name in ("t", "a", "b"):
                part.arrays[name].read_range(0, 100_000)
            part.status["b"].read_range(0, 100_000)
        assert sorted(calls) == [0, 1]
        monkeypatch.undo()


# --- found in the step-3 review ----------------------------------------------------


def test_a_csv_rewritten_between_columns_raises(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("t,x,y\n0,1,10\n1,2,20\n")
    spec = ss.from_csv(path, time="t", unit="s")
    with spec.open() as recording:
        part = next(recording.table_of("x").parts())
        part.arrays["x"].read_range(0, 2)
        path.write_text("t,x,y\n0,1,77\n1,2,88\n")
        os.utime(path, ns=(1, 1))
        with pytest.raises(ss.SourceChangedError):
            part.arrays["y"].read_range(0, 2)


def test_a_decrease_between_point_reads_raises(tmp_path):
    spec = _irregular(tmp_path, [0, 1, 2, -5, 4, 5])
    with spec.open() as recording:
        source = next(recording.table_of("t").parts()).arrays["t"]
        with pytest.raises(ss.SourceChangedError, match="row 3"):
            source.read_range(4, 6)


@pytest.mark.parametrize("rows", [66_000, 65_536, 10])
def test_after_with_nothing_new(tmp_path, rows):
    path = tmp_path / "x.bin"
    np.arange(rows, dtype="<f8").tofile(path)
    spec = ss.from_raw(path, "<f8", step="1 ms").checked()
    new = spec.after(spec)
    assert new.tables[0].parts == () and new.tables[0].first_position == rows


def test_after_compares_first_positions(tmp_path):
    path = tmp_path / "x.npy"
    spec = ss.from_npy(_npy(path, np.arange(10.0)).file.path, step="1 ms").checked()
    moved = dataclasses.replace(spec, tables=[dataclasses.replace(spec.tables[0], first_position=1000)])
    with pytest.raises(ss.SourceRewrittenError, match="position"):
        moved.after(spec)


def test_headerless_columns_share_a_file(tmp_path):
    path = tmp_path / "h.csv"
    path.write_text("0,1.5\n1,2.5\n")
    fmt = ss.CsvFormat(header=False)
    columns = [ss.Column("t", "double"), ss.Column("v", "double")]
    for check in (False, True):
        arrays = {"t": ss.CsvColumn(path, column_number=0, format=fmt),
                  "v": ss.CsvColumn(path, column_number=1, format=fmt)}
        spec = _spec(_table(index=ss.IrregularTime(column="t", unit="s"), columns=columns,
                            parts=[ss.Part(arrays)]))
        spec = spec.checked() if check else spec
        assert [_read(spec, n)[0].tolist() for n in ("v", "t")] == [[1.5, 2.5], [0, 1]]


def test_irregular_array_index_column_rules(tmp_path):
    with pytest.raises(ss.SpecError, match="nullable"):
        _table(index=ss.IrregularArray(column="x"), columns=[ss.Column("x", "double", nullable=True)])
    x = _npy(tmp_path / "x.npy", [3.0, 1.0, np.inf])
    spec = _spec(_table(index=ss.IrregularArray(column="x"), parts=[ss.Part({"x": x})]))
    with spec.open() as recording:
        source = next(recording.table_of("x").parts()).arrays["x"]
        assert source.read_range(0, 2).tolist() == [3.0, 1.0]  # any order
        with pytest.raises(ss.SourceChangedError, match="row 2"):
            source.read_range(0, 3)


def test_same_as_is_for_csv_only(tmp_path):
    _npy(tmp_path / "x.npy", [1.0]); _npy(tmp_path / "y.npy", [1.0])
    spec = _spec(_table(columns=[ss.Column("x", "double"), ss.Column("y", "double")], parts=[ss.Part(
        {"x": ss.Npy(tmp_path / "x.npy"), "y": ss.Npy(tmp_path / "y.npy")})])).checked()
    obj = spec.to_json(base=tmp_path)
    obj["tables"][0]["parts"][0]["arrays"]["y"]["check"] = {"kind": "sameAs", "column": "x"}
    with pytest.raises(ss.SpecError, match="CSV columns only"):
        ss.RecordingSpec.from_json(obj, base=tmp_path)


def test_checked_refuses_a_stored_type_its_column_cannot_take(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f["v"] = np.zeros(10)
        f["s"] = np.full(10, 0.5)
        f["i"] = np.arange(10)
    codes = [ss.StatusCode(0, "valid", "ok")]
    float_status = ss.RecordingSpec("a", [ss.Table("a", ss.NoIndex(), [ss.Column("v", "double")],
                                                   [ss.Part(arrays={"v": ss.Hdf5(path, "v")},
                                                            status={"v": ss.Hdf5(path, "s")})])],
                                    status_codes=codes)
    with pytest.raises(ss.SourceChangedError, match="integer column"):
        float_status.checked()
    integers_as_text = ss.RecordingSpec("a", [ss.Table("a", ss.NoIndex(), [ss.Column("v", "text")],
                                                       [ss.Part(arrays={"v": ss.Hdf5(path, "i")})])])
    with pytest.raises(ss.SourceChangedError, match="text column"):
        integers_as_text.checked()
