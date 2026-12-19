"""Level 2: RecordingSpec (doc/seriessource.md, section 7)."""

import dataclasses
import json
import os
import shutil
import time
from fractions import Fraction

import h5py
import numpy as np
import pytest

import seriessource as ss


def _npy(path, values):
    np.save(path, np.asarray(values))
    return ss.Npy(path)


T0 = "2026-12-18T09:00:00Z"


def _table(name="t", columns=None, parts=(), **kw):
    return ss.Table(name, columns=columns or [ss.Column("x", "double")], parts=parts, **kw)


def _timed(*parts, **kw):
    """A table of `x` on a datetime x range: each part (array, Range)."""
    return _table(columns=[ss.Column("time", "datetime"), ss.Column("x", "double")], x="time",
                  parts=[ss.Part({"time": r, "x": x}, **extra) for x, r, *more in parts
                         for extra in [more[0] if more else {}]], **kw)


def _spec(*tables, codes=None):
    return ss.RecordingSpec("r", tables=tables or [_table()], status_codes=codes)


def _read(spec, column):
    with spec.open() as recording:
        return [part.arrays[column].read(0, part.row_count) for part in recording.table_of(column).parts()]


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
    _spec(_table(parts=[ss.Part({"x": x}, status={"x": s})]), codes=ss.VALID_ABSENT)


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


def test_x_column_rules():
    cols = [ss.Column("t", "double"), ss.Column("x", "double")]
    _table(columns=cols, x="t")
    with pytest.raises(ss.SpecError, match="nullable"):
        _table(columns=[ss.Column("t", "double", nullable=True), ss.Column("x", "double")], x="t")
    with pytest.raises(ss.SpecError, match="x names one of its columns"):
        _table(columns=cols, x="q")
    with pytest.raises(ss.SpecError, match="dtype is one of datetime"):
        _table(columns=[ss.Column("t", "text"), ss.Column("x", "double")], x="t")
    with pytest.raises(ss.SpecError, match="gapOver .* goes with x"):
        _table(columns=cols, gap_over="1")
    with pytest.raises(ss.SpecError, match="gapOver is a number and a unit"):
        _table(columns=[ss.Column("t", "datetime"), ss.Column("x", "double")], x="t", gap_over="5")


def test_a_range_is_only_the_x_columns(tmp_path):
    x = _npy(tmp_path / "x.npy", [1.0])
    with pytest.raises(ss.SpecError, match="only the table's x column may be"):
        _table(parts=[ss.Part({"x": ss.Range("0", "1")})])
    with pytest.raises(ss.SpecError, match="startRow is a whole number from 0"):
        ss.Range(T0, "1 s", start_row=-1)
    with pytest.raises(ss.SpecError, match="is a moment"):
        _timed((x, ss.Range("5 s", "1 s")))
    with pytest.raises(ss.SpecError, match="give its rowCount"):
        _table(columns=[ss.Column("t", "double")], x="t", parts=[ss.Part({"t": ss.Range("0", "1")})])
    with pytest.raises(ss.SpecError, match="more than 0"):
        _timed((x, ss.Range(T0, "0 s")))
    with pytest.raises(ss.SpecError, match="whole numbers"):
        _table(columns=[ss.Column("t", "integer")], x="t", parts=[ss.Part({"t": ss.Range("0", "0.5")}, row_count=1)])
    with pytest.raises(ss.SpecError, match="column's unit, month"):
        _table(columns=[ss.Column("d", "date", unit="month")], x="d",
               parts=[ss.Part({"d": ss.Range("2024-01-01", "1 day")}, row_count=1)])
    with pytest.raises(ss.SpecError, match="holds datetimes"):
        _table(parts=[ss.Part({"x": ss.Npy(tmp_path / "x.npy", unit="s", origin=T0)})])


def test_overlap_found_when_counts_are_given(tmp_path):
    x = _npy(tmp_path / "x.npy", np.zeros(10))
    with pytest.raises(ss.SpecError, match="part 1 begins before part 0 ends"):
        _timed((x, ss.Range(T0, "1 ms"), {"row_count": 10}), (x, ss.Range(T0, "1 ms", start_row=9), {"row_count": 10}))
    _timed((x, ss.Range(T0, "1 ms"), {"row_count": 10}), (x, ss.Range(T0, "1 ms", start_row=10), {"row_count": 10}))


def test_overlap_found_when_read(tmp_path):
    x = _npy(tmp_path / "x.npy", np.zeros(10))
    spec = _spec(_timed((x, ss.Range(T0, "1 ms")), (x, ss.Range(T0, "1 ms", start_row=5))))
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
    spec = _spec(_timed((a, ss.Range(T0, "1 ms")), (b, ss.Range(T0, "1 ms", start_row=4)), first_position=10))
    with spec.open() as recording:
        parts = list(recording.table_of("x").parts())
        assert [p.positions for p in parts] == [(10, 14), (14, 17)]
        assert parts[1].x.start - parts[0].x.start == Fraction(4, 1000)
        assert parts[1].x.step == Fraction(1, 1000)
        assert parts[1].x.read(0, 1)[0] == np.datetime64("2026-12-18T09:00:00.004", "ns")
        assert [p.joins_previous for p in parts] == [False, True]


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
                        parts=[ss.Part({"s": s}, status={"s": st})]), codes=ss.VALID_ABSENT)
    with spec.open() as recording:
        (part,) = recording.table_of("s").parts()
        assert part.arrays["s"].read(0, 2).tolist() == [0, 3]
        with pytest.raises(ss.SourceChangedError, match="row 2: category code 9"):
            part.arrays["s"].read(0, 3)
        with pytest.raises(ss.SourceChangedError, match="row 2: status code 2 is not declared"):
            part.status["s"].read(0, 3)


def _irregular(tmp_path, *parts, origins=None):
    specs = []
    for n, values in enumerate(parts):
        t = _npy(tmp_path / f"t{n}.npy", np.asarray(values, dtype=float))
        if origins is not None:
            t = dataclasses.replace(t, unit="s", origin=origins[n])
        x = _npy(tmp_path / f"x{n}.npy", np.zeros(len(values)))
        specs.append(ss.Part({"t": t, "x": x}))
    dtype = "double" if origins is None else "datetime"
    return _spec(_table(x="t", columns=[ss.Column("t", dtype, unit=None if origins else "s"),
                                        ss.Column("x", "double")], parts=specs))


def test_irregular_times_may_not_decrease(tmp_path):
    spec = _irregular(tmp_path, [0, 1, 1, 0.5])
    with spec.open() as recording:
        (part,) = recording.table_of("t").parts()
        # The whole block is checked, whichever rows are read (found in review:
        # point reads could otherwise miss a decrease between them).
        with pytest.raises(ss.SourceChangedError, match="row 3"):
            part.arrays["t"].read(0, 1)
    assert _read(_irregular(tmp_path, [0, 1, 1, 2]), "t")[0].tolist() == [0, 1, 1, 2]  # equal is fine


def test_irregular_times_across_parts(tmp_path):
    spec = _irregular(tmp_path, [0, 5], [4, 6])
    with spec.open() as recording:
        parts = list(recording.table_of("t").parts())
        with pytest.raises(ss.SourceChangedError, match="first row"):
            parts[1].arrays["t"].read(0, 2)
    # Trials each counting from 0, each from its own origin, are in order.
    ok = _irregular(tmp_path, [0, 5], [0, 1], origins=[T0, "2026-12-18T09:00:10Z"])
    assert [v.tolist() for v in _read(ok, "t")] == [
        [np.datetime64(T0[:-1], "ns").astype(int), np.datetime64("2026-12-18T09:00:05", "ns").astype(int)],
        [np.datetime64("2026-12-18T09:00:10", "ns").astype(int), np.datetime64("2026-12-18T09:00:11", "ns").astype(int)]]
    late = _irregular(tmp_path, [0, 5], [0, 1], origins=[T0, "2026-12-18T09:00:01Z"])
    with late.open() as recording, pytest.raises(ss.SourceChangedError, match="first row"):
        list(recording.table_of("t").parts())[1].arrays["t"].read(0, 1)


def test_x_column_has_no_nan(tmp_path):
    spec = _irregular(tmp_path, [0, np.nan])
    with spec.open() as recording, pytest.raises(ss.SourceChangedError, match="not a place"):
        next(recording.table_of("t").parts()).arrays["t"].read(0, 2)


def test_calendar_columns(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("month,v\n2024-01,1\n2024-03,2\n2024-02,3\n")
    spec = ss.from_csv(path, x='month', columns=[ss.Column('month', 'calendarPeriod')])
    with spec.open() as recording:
        source = next(recording.table_of("v").parts()).arrays["month"]
        with pytest.raises(ss.SourceChangedError, match="row 2"):
            source.read(0, 1)
    path.write_text("day,v\n2024-01-01,1\n2024-02-03,2\n")
    spec = ss.from_csv(path, x='day', columns=[ss.Column('day', 'date', unit='month')])
    with spec.open() as recording, pytest.raises(ss.SourceChangedError, match="first day of a month"):
        next(recording.table_of("v").parts()).arrays["day"].read(0, 2)


def test_closing_closes_every_reader(tmp_path):
    x = _npy(tmp_path / "x.npy", [1.0])
    recording = _spec(_table(parts=[ss.Part({"x": x})])).open()
    source = next(recording.table_of("x").parts()).arrays["x"]
    recording.close()
    with pytest.raises(ss.Error, match="closed"):
        source.read(0, 1)


# --- JSON, sameAs, save and load ----------------------------------------------------


def _csv_spec(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("t,x,ok\n0,1.5,0\n1,2.5,1\n")
    return ss.from_csv(path, x='t', status={'x': 'ok'}, columns=[ss.Column('t', 'double', unit='s')])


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
        _spec(ss.Table("t", columns=mixed.tables[0].columns, x="t", parts=[ss.Part(
            {**part.arrays, "x": ss.Csv(tmp_path / "a.csv", "x")}, status=part.status)]), codes=ss.VALID_ABSENT)


def test_same_as_a_status_array(tmp_path):
    """A file of status codes alone: sameAs names a status array."""
    (tmp_path / "s.csv").write_text("a,b\n0,0\n1,0\n")
    x = _npy(tmp_path / "x.npy", [1.0, 2.0])
    y = _npy(tmp_path / "y.npy", [1.0, 2.0])
    spec = _spec(_table(columns=[ss.Column("x", "double"), ss.Column("y", "double")], parts=[ss.Part(
        {"x": x, "y": y}, status={"x": ss.Csv(tmp_path / "s.csv", "a"),
                                  "y": ss.Csv(tmp_path / "s.csv", "b")})]), codes=ss.VALID_ABSENT).checked()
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
    spec = ss.from_npy(tmp_path / 'a' / 'x.npy', step='1 ms', columns=[ss.Column('x', 'double', unit='mm')]).checked()
    spec.save(tmp_path / "a" / "r.ssrec")
    shutil.move(tmp_path / "a", tmp_path / "b")
    moved = ss.load(tmp_path / "b" / "r.ssrec")
    assert moved.data_sha256() == spec.data_sha256()
    relabelled = ss.from_npy(tmp_path / 'b' / 'x.npy', step='1 ms', id='other', columns=[ss.Column('x', 'double', unit='m')]).checked()
    assert relabelled.data_sha256() == spec.data_sha256()
    assert ss.from_npy(tmp_path / "b" / "x.npy", step="2 ms").checked().data_sha256() != spec.data_sha256()
    assert ss.from_npy(tmp_path / 'b' / 'x.npy', step='1 ms', columns=[ss.Column('x', 'integer')]) \
        .tables[0].columns["x"].dtype == "integer"


def test_identity_of_a_range_is_its_first_value(tmp_path):
    x = _npy(tmp_path / "x.npy", np.arange(3.0)).checked()
    one = _spec(_timed((x, ss.Range("2026-12-18T09:00:01Z", "1 ms"))))
    two = _spec(_timed((x, ss.Range("2026-12-18T09:00:00.000Z", "0.001 s", start_row=1000))))
    assert one.data_sha256() == two.data_sha256()
    assert one.content_sha256() != two.content_sha256()  # as written
    three = _spec(_timed((x, ss.Range("2026-12-18T09:00:01Z", "2 ms"))))
    assert one.data_sha256() != three.data_sha256()
    assert one.tables[0].array_identity(0, "arrays", "time") == ss.digest(
        {"kind": "range", "first": {"moment": "1797584401"}, "step": {"seconds": "1/1000"}, "rows": 3,
         "readAs": {"dtype": "datetime"}})


def test_identity_leaves_out_what_changes_no_value(tmp_path):
    x = _npy(tmp_path / "x.npy", np.arange(3.0)).checked()

    def spec(**column):
        return _spec(_table(columns=[ss.Column("x", "double", **column)], parts=[ss.Part({"x": x}, row_count=3)]))

    assert spec().data_sha256() == spec(nullable=True, label="X", unit="N", description="d").data_sha256()


# --- renamed and helpers --------------------------------------------------------------


def test_renamed(tmp_path):
    spec = _csv_spec(tmp_path).renamed({"t": "time", "x": "force"})
    table = spec.tables[0]
    assert table.columns.names() == ["time", "force"] and table.x == "time"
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
    assert spec.tables[0].x is None and spec.id == "a"
    with pytest.raises(ss.SpecError, match="enum"):
        ss.from_hdf5(path, "/e")
    with pytest.raises(ss.SpecError, match="float16"):
        ss.from_hdf5(path, "/h")
    with pytest.raises(ss.SpecError, match="give one"):
        ss.from_hdf5(path, "/b/x", step="1 s", x="x")


def test_helpers_refuse_an_array_that_is_not_1d_at_once(tmp_path):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f["m"] = np.zeros((10, 3))
        f["x"] = np.zeros(10)
        f["s"] = np.zeros((10, 2), dtype=np.int8)
    with pytest.raises(ss.SpecError, match="2-D: name a column"):
        ss.from_hdf5(path, "/m")
    with pytest.raises(ss.SpecError, match="2-D"):
        ss.from_hdf5(path, "/x", status={"x": "/s"})
    np.save(tmp_path / "m.npy", np.zeros((10, 3)))
    with pytest.raises(ss.SpecError, match="2-D"):
        ss.from_npy(tmp_path / "m.npy")


def test_from_hdf5_status_may_be_a_column_of_a_2d_dataset(tmp_path):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f["x"] = np.arange(4.0)
        f["s"] = np.array([[0, 0], [0, 1], [0, 0], [1, 0]], dtype=np.int8)
    spec = ss.from_hdf5(path, "/x", status={"x": ("/s", 1)}).checked()
    status = spec.tables[0].parts[0].status["x"]
    assert (status.dataset, status.column) == ("/s", 1)
    with spec.open() as recording:
        (part,) = recording.table_of("x").parts()
        assert part.status["x"].read(0, 4).tolist() == [0, 1, 0, 0]
    with pytest.raises(ss.SpecError, match="no column 2"):
        ss.from_hdf5(path, "/x", status={"x": ("/s", 2)})
    with pytest.raises(ss.SpecError, match="name a column"):
        ss.from_hdf5(path, "/x", status={"x": "/s"})
    with pytest.raises(ss.SpecError, match="the status of 'x'"):
        ss.from_hdf5(path, "/x", status={"x": ("/s", "s")})


def test_from_csv_reads_only_the_header(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("t,x\n0,oops\n")
    spec = ss.from_csv(path, x='t', columns=[ss.Column('t', 'double', unit='s')])
    assert [(c.name, c.dtype) for c in spec.tables[0].columns] == [("t", "double"), ("x", "double")]
    with pytest.raises(ss.SpecError, match="codes="):
        ss.from_csv(path, codes=ss.VALID_ABSENT)
    with pytest.raises(ss.SpecError, match="not a column"):
        ss.from_csv(path, columns=[ss.Column('q', 'text')])
    assert ss.from_csv(path, x='t', columns=[ss.Column('t', 'datetime')]).tables[0].columns["t"].dtype == "datetime"
    with pytest.raises(ss.SpecError, match="give one"):
        ss.from_csv(path, x='t', step='1 s')


# --- after ---------------------------------------------------------------------------


def _log(path, rows):
    path.write_text("t,x\n" + "".join(f"{i},{i * 0.5}\n" for i in rows))
    return ss.from_csv(path, x='t', columns=[ss.Column('t', 'double', unit='s')]).checked()


def test_after_gives_the_new_rows(tmp_path):
    path = tmp_path / "log.csv"
    before = _log(path, range(100_000))
    now = _log(path, range(150_000))
    new = now.after(before)
    with new.open() as recording:
        (part,) = recording.table_of("x").parts()
        assert part.positions == (100_000, 150_000)
        assert part.arrays["t"].read(0, 2).tolist() == [100_000, 100_001]
    assert now.after(now).tables[0].parts == ()  # nothing new
    assert now.after(now).tables[0].first_position == 150_000


def test_after_checks_the_order_where_the_increment_begins(tmp_path):
    path = tmp_path / "log.csv"
    before = _log(path, range(10))
    with open(path, "a") as out:
        out.write("3,1\n")
    now = ss.from_csv(path, x='t', columns=[ss.Column('t', 'double', unit='s')]).checked()
    with pytest.raises(ss.SourceChangedError, match="decrease"):
        now.after(before)


def test_after_refuses_rewritten_rows(tmp_path):
    path = tmp_path / "log.csv"
    before = _log(path, range(10))
    text = path.read_text().replace("\n3,1.5\n", "\n3,9.5\n")
    path.write_text(text + "10,5.0\n")
    with pytest.raises(ss.SourceRewrittenError):
        ss.from_csv(path, x='t', columns=[ss.Column('t', 'double', unit='s')]).checked().after(before)


def test_after_needs_checks(tmp_path):
    path = tmp_path / "log.csv"
    before = _log(path, range(3))
    with pytest.raises(ss.SpecError, match="checked"):
        ss.from_csv(path, x='t', columns=[ss.Column('t', 'double', unit='s')]).after(before)


def test_after_binary_trims_the_check(tmp_path):
    path = tmp_path / "x.npy"
    before = ss.from_npy(_npy(path, np.arange(100_000.0)).file.path, step="1 ms").checked()
    np.save(path, np.arange(200_000.0))
    new = ss.from_npy(path, step="1 ms").checked().after(before)
    array = new.tables[0].parts[0].arrays["x"]
    assert array.rows == (100_000, 200_000) and array.check.first_block == 1
    assert new.tables[0].parts[0].arrays["time"] == ss.Range("0", "0.001", start_row=100_000)
    assert _read(new, "x")[0][:2].tolist() == [100_000.0, 100_001.0]



def test_a_part_reads_each_csv_once(tmp_path, monkeypatch):
    import seriessource.csvarrays as module
    path = tmp_path / "w.csv"
    path.write_text("t,a,b,ok\n" + "".join(f"{i},{i},{i * 2},0\n" for i in range(100_000)))
    spec = ss.from_csv(path, x='t', status={'b': 'ok'}, columns=[ss.Column('t', 'double', unit='s')])
    for checked in (False, True):
        calls = []
        read = module._CsvCore._read_block
        monkeypatch.setattr(module._CsvCore, "_read_block", lambda self, *a: (calls.append(a[0]), read(self, *a))[1])
        with (spec.checked() if checked else spec).open() as recording:
            (part,) = recording.table_of("a").parts()
            for name in ("t", "a", "b"):
                part.arrays[name].read(0, 100_000)
            part.status["b"].read(0, 100_000)
        assert sorted(calls) == [0, 1]
        monkeypatch.undo()


# --- found in the step-3 review ----------------------------------------------------


def test_a_csv_rewritten_between_columns_raises(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("t,x,y\n0,1,10\n1,2,20\n")
    spec = ss.from_csv(path, x='t', columns=[ss.Column('t', 'double', unit='s')])
    with spec.open() as recording:
        part = next(recording.table_of("x").parts())
        part.arrays["x"].read(0, 2)
        path.write_text("t,x,y\n0,1,77\n1,2,88\n")
        os.utime(path, ns=(1, 1))
        with pytest.raises(ss.SourceChangedError):
            part.arrays["y"].read(0, 2)


def test_a_decrease_between_point_reads_raises(tmp_path):
    spec = _irregular(tmp_path, [0, 1, 2, -5, 4, 5])
    with spec.open() as recording:
        source = next(recording.table_of("t").parts()).arrays["t"]
        with pytest.raises(ss.SourceChangedError, match="row 3"):
            source.read(4, 6)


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
        arrays = {"t": ss.Csv(path, column_number=0, format=fmt),
                  "v": ss.Csv(path, column_number=1, format=fmt)}
        spec = _spec(_table(x="t", columns=columns, parts=[ss.Part(arrays)]))
        spec = spec.checked() if check else spec
        assert [_read(spec, n)[0].tolist() for n in ("v", "t")] == [[1.5, 2.5], [0, 1]]


def test_a_column_that_is_not_x_has_any_order(tmp_path):
    x = _npy(tmp_path / "x.npy", [3.0, 1.0, np.inf])
    spec = _spec(_table(parts=[ss.Part({"x": x})]))
    assert _read(spec, "x")[0].tolist() == [3.0, 1.0, np.inf]  # unordered: a plot may still pick it as its x
    with spec.open() as recording:
        (part,) = recording.table_of("x").parts()
        assert part.x is None and part.joins_previous is False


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
    codes = [ss.StatusCode(0, "valid", label="ok")]
    float_status = ss.RecordingSpec("a", tables=[ss.Table("a", columns=[ss.Column("v", "double")],
                                                   parts=[ss.Part(arrays={"v": ss.Hdf5(path, "v")},
                                                            status={"v": ss.Hdf5(path, "s")})])],
                                    status_codes=codes)
    with pytest.raises(ss.SourceChangedError, match="integer column"):
        float_status.checked()
    integers_as_text = ss.RecordingSpec("a", tables=[ss.Table("a", columns=[ss.Column("v", "text")],
                                                       parts=[ss.Part(arrays={"v": ss.Hdf5(path, "i")})])])
    with pytest.raises(ss.SourceChangedError, match="text column"):
        integers_as_text.checked()


# --- wide recordings ------------------------------------------------------------------


def test_a_recording_of_5000_columns_is_made_and_searched_in_linear_time(tmp_path):
    # Quadratic checks took 0.2 s to make a spec of 5,000 columns, as long
    # again to replace it, and 1 s to look each column up: over 2 s in all
    # here. Linear ones take a few ms; the bound is generous, so a slow
    # machine does not fail it.
    np.save(tmp_path / "v.npy", np.arange(3.0))
    names = [f"c{i}" for i in range(5000)]
    table = ss.Table("t", columns=[ss.Column(n, "double") for n in names], parts=[ss.Part({n: ss.Npy(tmp_path / "v.npy")
                                                                            for n in names})])
    began = time.perf_counter()
    spec = ss.RecordingSpec("r", tables=[table, ss.Table("u", columns=[ss.Column("other", "double")],
                                                 parts=[ss.Part({"other": ss.Npy(tmp_path / "v.npy")})])])
    spec = dataclasses.replace(spec, title="wide")
    assert all(spec.column(n).name == n and spec.table_of(n) is spec.tables[0] for n in names)
    assert spec.table_of("other").name == "u" and spec.tables[0].columns[names[-1]].name == names[-1]
    assert time.perf_counter() - began < 0.5
    with pytest.raises(KeyError):
        spec.column("nothing")
    with pytest.raises(ss.SpecError, match="'c7' is in two tables"):
        ss.RecordingSpec("r", tables=[table, ss.Table("u", columns=[ss.Column("c7", "double")],
                                               parts=[ss.Part({"c7": ss.Npy(tmp_path / "v.npy")})])])


# --- one column through every part (recording.column) ------------------------------


def test_a_column_reads_through_every_part(tmp_path):
    a, b = _npy(tmp_path / "a.npy", [1.0, 2.0, 3.0]), _npy(tmp_path / "b.npy", [4.0, 5.0])
    empty = _npy(tmp_path / "e.npy", np.zeros(0))
    spec = _spec(_table(parts=[ss.Part({"x": a}), ss.Part({"x": empty}), ss.Part({"x": b})]))
    with spec.open() as recording:
        column = recording.column("x")
        assert column.positions == (0, 5) and column.length == 5 and column.dtype == np.float64
        assert column.read().tolist() == [1, 2, 3, 4, 5]
        assert column.read(2, 4).tolist() == [3, 4]
        assert column.read(3, 3).tolist() == []
        assert column.status is None
        with pytest.raises(IndexError):
            column.read(4, 6)


def test_a_column_is_read_by_table_position(tmp_path):
    a = _npy(tmp_path / "a.npy", [1.0, 2.0, 3.0])
    spec = _spec(_table(parts=[ss.Part({"x": a})], first_position=100))
    with spec.open() as recording:
        column = recording.column("x")
        assert column.positions == (100, 103)
        assert column.read(101, 103).tolist() == [2, 3]
        with pytest.raises(IndexError):
            column.read(0, 1)


def test_a_columns_status_reads_through_every_part(tmp_path):
    x = [_npy(tmp_path / f"x{i}.npy", [1.0, 2.0]) for i in range(2)]
    s = [_npy(tmp_path / f"s{i}.npy", [0, i]) for i in range(2)]
    spec = _spec(_table(parts=[ss.Part({"x": x[i]}, status={"x": s[i]}) for i in range(2)]), codes=ss.VALID_ABSENT)
    with spec.open() as recording:
        assert recording.column("x").status.read().tolist() == [0, 0, 0, 1]
    unmarked = _spec(_table(parts=[ss.Part({"x": x[0]}, status={"x": s[0]}), ss.Part({"x": x[1]})]),
                     codes=ss.VALID_ABSENT)
    with unmarked.open() as recording:
        assert recording.column("x").status.read(0, 2).tolist() == [0, 0]
        with pytest.raises(ss.SpecError, match="gives no status"):
            recording.column("x").status.read()


def test_a_range_x_column_reads_as_its_values(tmp_path):
    a = _npy(tmp_path / "a.npy", [1.0, 2.0, 3.0])
    spec = _spec(_table(columns=[ss.Column("t", "double", unit="s"), ss.Column("x", "double")], x="t",
                        parts=[ss.Part({"t": ss.Range(0, "0.5"), "x": a})]))
    with spec.open() as recording:
        assert recording.column("t").read().tolist() == [0.0, 0.5, 1.0]


def test_fields_after_the_name_are_keywords():
    with pytest.raises(TypeError):
        ss.Column("force", "double", "N")
    assert ss.Column("force", "double", unit="N").unit == "N"
    with pytest.raises(TypeError):
        ss.Table("t", [ss.Column("x", "double")])


def test_tables_by_name_table_of_and_row_count(tmp_path):
    a, b = _npy(tmp_path / "a.npy", [1.0, 2.0]), _npy(tmp_path / "b.npy", [3.0])
    spec = _spec(_table("one", parts=[ss.Part({"x": a})]),
                 _table("two", columns=[ss.Column("y", "double"), ss.Column("z", "double")],
                        parts=[ss.Part({"y": b, "z": b})]))
    assert spec.tables["two"].name == "two" and spec.tables[0].name == "one"
    assert spec.table_of("y", "z").name == "two"
    with pytest.raises(ss.SpecError, match="more than one table"):
        spec.table_of("x", "y")
    with pytest.raises(KeyError):
        spec.table_of("nothing")
    assert spec.tables["one"].row_count is None
    assert spec.checked().tables["one"].row_count == 2
    with spec.open() as recording:
        assert recording.tables["two"].name == "two"
        assert recording.table_of("y", "z") is recording.tables["two"]


def test_helpers_take_columns_a_table_name_and_a_column_of_a_2d_dataset(tmp_path):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f["m"] = np.arange(30.0).reshape(10, 3)
    spec = ss.from_hdf5(path, {"force": ("/m", 2)}, table="rig", step="1 ms",
                        columns=[ss.Column("force", "double", unit="N", label="Force", nullable=True)])
    table = spec.tables["rig"]
    assert table.columns["force"] == ss.Column("force", "double", unit="N", label="Force", nullable=True)
    assert table.parts[0].arrays["force"] == ss.Hdf5(path, "/m", column=2)
    with spec.open() as recording:
        assert recording.column("force").read(0, 3).tolist() == [2.0, 5.0, 8.0]
    with pytest.raises(ss.SpecError, match="no column 3"):
        ss.from_hdf5(path, {"force": ("/m", 3)})
    with pytest.raises(ss.SpecError, match="not a column"):
        ss.from_hdf5(path, {"force": ("/m", 0)}, columns=[ss.Column("other", "double")])
    with pytest.raises(ss.SpecError, match="ss.Column"):
        ss.from_hdf5(path, {"force": ("/m", 0)}, columns=[("force", "double")])


def test_from_csv_headers_name_and_rename_columns(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("Time (s),Force (N),Other\n0,1,2\n")
    spec = ss.from_csv(path, {"time": "Time (s)", "force": "Force (N)"}, x="time",
                       columns=[ss.Column("time", "double", unit="s")])
    assert spec.tables[0].columns.names() == ["time", "force"]
    assert spec.tables[0].parts[0].arrays["force"] == ss.Csv(path, "Force (N)")
    assert ss.from_csv(path, ["Other"]).tables[0].columns.names() == ["Other"]


def test_a_step_names_its_column_one_way_in_the_helpers_and_the_writer(tmp_path):
    np.save(tmp_path / "v.npy", np.arange(3.0))
    for step, start, name in (("1 day", "2024-03-30", "day"), ("1 month", "2024-01", "month"),
                              ("1 ms", None, "time")):
        helped = ss.from_npy(tmp_path / "v.npy", step=step, start=start).tables[0]
        out = ss.RecordingWriter(tmp_path / f"{name}.h5")
        out.table("t", step=step, start=start, columns=[ss.Column("w", "double")])
        out.write("t", {"w": [1.0]})
        out.close()
        assert helped.x == out.spec.tables[0].x == name


def test_is_checked(tmp_path):
    _npy(tmp_path / "x.npy", [1.0, 2.0])
    spec = ss.from_npy(tmp_path / "x.npy", step="1 ms")
    assert not spec.is_checked and spec.checked().is_checked
