"""RecordingWriter (doc/seriessource.md, section 12): exact round trips, the
spec it gives, files that appear whole, rollover and the template that
reads the rolled files."""

import datetime
import json
import os
from dataclasses import replace

import h5py
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import seriessource as ss
from seriessource.csvarrays import Csv

FORMATS = ["run.h5", "run.csv"]
SETTINGS = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


def column(spec, name):
    with spec.open() as recording:
        parts = [p.arrays[name].read(0, p.row_count) for p in recording.table_of(name).parts()]
    return np.concatenate(parts) if parts else np.empty(0)


def write(path, columns, values, **options):
    if "rollover" not in options:
        options.setdefault("overwrite", True)  # hypothesis writes one path many times
    with ss.RecordingWriter(path, **options) as out:
        out.table("t", columns=columns)
        out.write("t", values)
    return out.spec


def unchecked(spec):
    """The same spec without checks, extents or row counts."""
    def bare(array):
        if isinstance(array, ss.Range):
            return array
        if isinstance(array, Csv):
            return replace(array, byte_range=None, check=None)
        return replace(array, rows=None, check=None)
    tables = [replace(t, parts=[replace(p, arrays={k: bare(v) for k, v in p.arrays.items()},
                                        status={k: bare(v) for k, v in p.status.items()} if p.status else None,
                                        row_count=None) for p in t.parts]) for t in spec.tables]
    return replace(spec, tables=tables)


# --- exact round trips (property tests) --------------------------------------------------


@pytest.mark.parametrize("name", FORMATS)
@SETTINGS
@given(values=st.lists(st.floats(allow_nan=True, allow_infinity=True), max_size=40))
def test_float64_round_trip(tmp_path, name, values):
    array = np.array(values, dtype=np.float64)
    spec = write(tmp_path / name, [ss.Column("v", "double")], {"v": array})
    back = column(spec, "v")
    assert back.dtype == np.float64
    assert np.array_equal(back, array, equal_nan=True)
    assert np.array_equal(np.signbit(back[~np.isnan(back)]), np.signbit(array[~np.isnan(array)]))  # -0.0 kept


@pytest.mark.parametrize("name", FORMATS)
@SETTINGS
@given(values=st.lists(st.floats(width=32, allow_nan=True, allow_infinity=True), max_size=40))
def test_float32_round_trip(tmp_path, name, values):
    array = np.array(values, dtype=np.float32)
    spec = write(tmp_path / name, [ss.Column("v", "double")], {"v": array})
    assert np.array_equal(column(spec, "v"), array.astype(np.float64), equal_nan=True)
    if name.endswith(".h5") and values:
        with h5py.File(tmp_path / name) as f:
            assert f["t/v"].dtype == np.float32   # stored as given


nullable_text = st.lists(st.one_of(st.none(), st.text(max_size=8)), max_size=30)


@SETTINGS
@given(values=nullable_text)
def test_nullable_text_round_trip_csv(tmp_path, values):
    spec = write(tmp_path / "run.csv", [ss.Column("s", "text", nullable=True), ss.Column("n", "integer")],
                 {"s": np.array(values, dtype=object), "n": np.arange(len(values))})
    assert column(spec, "s").tolist() == values


@SETTINGS
@given(values=st.lists(st.one_of(st.none(), st.text(st.characters(blacklist_characters="\x00", blacklist_categories=("Cs",)), min_size=1,
                                                     max_size=8)), max_size=30))
def test_nullable_text_round_trip_hdf5(tmp_path, values):
    spec = write(tmp_path / "run.h5", [ss.Column("s", "text", nullable=True)], {"s": np.array(values, dtype=object)})
    assert column(spec, "s").tolist() == values


@pytest.mark.parametrize("name", FORMATS)
def test_empty_text_and_one_column(tmp_path, name):
    values = ["", "a", "NA", "x,y", 'q"q', "line\nend", "cr\r", " pad "]
    spec = write(tmp_path / name, [ss.Column("s", "text")], {"s": values})
    assert column(spec, "s").tolist() == values


def test_one_column_csv_with_no_values(tmp_path):
    spec = write(tmp_path / "run.csv", [ss.Column("v", "double")], {"v": [1.0, np.nan, 2.0]})
    assert "NA" in (tmp_path / "run.csv").read_text()     # an empty line would raise
    assert np.array_equal(column(spec, "v"), [1.0, np.nan, 2.0], equal_nan=True)


nanoseconds = st.integers(min_value=-(2**63) + 1, max_value=2**63 - 1)


@pytest.mark.parametrize("name", FORMATS)
@SETTINGS
@given(values=st.lists(st.one_of(st.none(), nanoseconds), max_size=30))
def test_datetime_round_trip_to_the_nanosecond(tmp_path, name, values):
    array = np.array([np.datetime64("NaT") if v is None else np.datetime64(v, "ns") for v in values],
                     dtype="datetime64[ns]")
    spec = write(tmp_path / name, [ss.Column("t", "datetime", nullable=True)], {"t": array})
    back = column(spec, "t")
    if values:
        assert back.dtype == np.dtype("datetime64[ns]")
        assert np.array_equal(back.view(np.int64), array.view(np.int64))


@pytest.mark.parametrize("name", FORMATS)
@SETTINGS
@given(ints=st.lists(st.one_of(st.none(), st.integers(-(2**53), 2**53)), max_size=30),
       bools=st.lists(st.one_of(st.none(), st.booleans()), max_size=30),
       days=st.lists(st.one_of(st.none(), st.dates(datetime.date(1, 1, 1), datetime.date(9999, 12, 31))), max_size=30))
def test_nullable_numbers_booleans_dates(tmp_path, name, ints, bools, days):
    rows = min(len(ints), len(bools), len(days))
    ints, bools, days = ints[:rows], bools[:rows], days[:rows]
    spec = write(tmp_path / name, [ss.Column("i", "integer", nullable=True), ss.Column("b", "boolean", nullable=True),
                                   ss.Column("d", "date", nullable=True)],
                 {"i": np.array(ints, dtype=object), "b": np.array(bools, dtype=object),
                  "d": np.array(days, dtype=object)})
    expect = lambda xs: [np.nan if x is None else float(x) for x in xs]  # noqa: E731
    assert np.array_equal(column(spec, "i"), expect(ints), equal_nan=True)
    assert np.array_equal(column(spec, "b"), expect(bools), equal_nan=True)
    assert column(spec, "d").tolist() == days


@pytest.mark.parametrize("name", FORMATS)
def test_many_blocks_round_trip(tmp_path, name):
    rng = np.random.default_rng(3)
    rows = 2 * ss.BLOCK_ROWS + 123
    x = rng.standard_normal(rows) * 10.0 ** rng.integers(-300, 300, rows)
    t = np.sort(rng.integers(0, 2**62, rows)).view("datetime64[ns]")
    with ss.RecordingWriter(tmp_path / name) as out:
        out.table("t", x="t", columns=[ss.Column("t", "datetime"), ss.Column("x", "double")])
        for start in range(0, rows, 50_000):
            out.write("t", {"t": t[start:start + 50_000], "x": x[start:start + 50_000]})
    assert len(out.spec.tables[0].parts[0].arrays["x"].check.blocks) == 3
    assert np.array_equal(column(out.spec, "x"), x)
    assert np.array_equal(column(out.spec, "t"), t)


# --- refused ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", FORMATS)
@pytest.mark.parametrize("value", [datetime.datetime(2026, 1, 1), "2026-01-01T09:00:00"])
def test_naive_datetimes_are_refused(tmp_path, name, value):
    with pytest.raises(ValueError, match="give a time zone, or use date"):
        write(tmp_path / name, [ss.Column("t", "datetime")], {"t": [value]})
    assert not os.listdir(tmp_path)


def test_aware_datetimes_and_strings_with_offsets(tmp_path):
    aware = datetime.datetime(2026, 1, 1, 10, tzinfo=datetime.timezone(datetime.timedelta(hours=1)))
    spec = write(tmp_path / "run.h5", [ss.Column("t", "datetime")], {"t": [aware, "2026-01-01T09:00:00.5Z"]})
    assert column(spec, "t").tolist() == [np.datetime64("2026-01-01T09:00:00", "ns").item(),
                                          np.datetime64("2026-01-01T09:00:00.5", "ns").item()]


def test_pandas_naive_datetimes_are_refused(tmp_path):
    pd = pytest.importorskip("pandas")
    with pytest.raises(ValueError, match="no time zone"):
        write(tmp_path / "run.h5", [ss.Column("t", "datetime")], {"t": pd.Series(pd.to_datetime(["2026-01-01"]))})
    aware = pd.Series(pd.to_datetime(["2026-01-01T00:00:00.000000001"]).tz_localize("Europe/London"))
    spec = write(tmp_path / "ok.h5", [ss.Column("t", "datetime")], {"t": aware})
    assert column(spec, "t")[0] == np.datetime64("2026-01-01T00:00:00.000000001")


@pytest.mark.parametrize("name", FORMATS)
def test_nullable_is_said_never_inferred(tmp_path, name):
    for dtype, value in (("integer", None), ("text", None), ("datetime", np.datetime64("NaT")), ("boolean", None)):
        with pytest.raises(ValueError, match="not nullable"):
            write(tmp_path / name, [ss.Column("c", dtype)], {"c": np.array([value], dtype=object)})
    # NaN is a double's value, nullable or not
    write(tmp_path / name, [ss.Column("c", "double")], {"c": [np.nan]})


def test_values_a_type_cannot_hold_are_refused(tmp_path):
    cases = [("integer", [1.5]), ("natural", [-1]), ("boolean", [2]), ("double", [2**60]),
             ("calendarPeriod", ["2024-13"]), ("text", [3]), ("date", [datetime.datetime(2026, 1, 1)]),
             ("datetime", [datetime.date(2026, 1, 1)])]
    for dtype, values in cases:
        with pytest.raises((ValueError, TypeError)):
            write(tmp_path / "x.h5", [ss.Column("c", dtype)], {"c": values})
    with pytest.raises(ValueError, match="nullable"):
        write(tmp_path / "x.h5", [ss.Column("c", "integer", nullable=True)], {"c": [2**60]})
    with pytest.raises(ValueError, match="empty text"):
        write(tmp_path / "x.h5", [ss.Column("c", "text", nullable=True)], {"c": [""]})
    with pytest.raises(ValueError, match="categories"):
        write(tmp_path / "x.h5", [ss.Column("c", "category")], {"c": ["idle"]})
    with pytest.raises(TypeError, match="text"):
        write(tmp_path / "x.csv", [ss.Column("c", "category")], {"c": [3]})
    with pytest.raises(ValueError, match="float32"):
        with ss.RecordingWriter(tmp_path / "x.h5") as out:
            out.table("t", columns=[ss.Column("c", "double")])
            out.write("t", {"c": np.array([1.0], dtype=np.float32)})
            out.write("t", {"c": np.array([0.1])})
    assert not os.listdir(tmp_path)


def test_writes_are_checked(tmp_path):
    with ss.RecordingWriter(tmp_path / "x.h5") as out:
        out.table("t", x="t", columns=[ss.Column("t", "double", unit="s"), ss.Column("v", "double")],
                  status=["v"])
        with pytest.raises(ValueError, match="every column"):
            out.write("t", {"t": [1.0]})
        with pytest.raises(ValueError, match="one length"):
            out.write("t", {"t": [1.0], "v": [1.0, 2.0]})
        with pytest.raises(ValueError, match="decrease"):
            out.write("t", {"t": [2.0, 1.0], "v": [1.0, 2.0]})
        with pytest.raises(ValueError, match="has a place"):
            out.write("t", {"t": [np.nan], "v": [1.0]})
        with pytest.raises(ValueError, match="status codes"):
            out.write("t", {"t": [1.0], "v": [1.0]}, status={"v": [5]})
        out.write("t", {"t": [3.0], "v": [1.0]})
        with pytest.raises(ValueError, match="decrease"):
            out.write("t", {"t": [2.0], "v": [1.0]})   # against the write before
        out.write("t", {"t": [3.0], "v": [1.0]}, status={"v": [1]})
    with out.spec.open() as recording:
        assert next(recording.table_of("v").parts()).status["v"].read(0, 2).tolist() == [0, 1]


# --- the spec it gives ------------------------------------------------------------------


def _mixed(out):
    out.table("t", step="1/3 s", start="2026-12-18T09:00:00Z",
              columns=[ss.Column("x", "double", unit="mm"), ss.Column("n", "integer", nullable=True),
                       ss.Column("s", "category", categories={1: "a", 2: "b"}), ss.Column("note", "text")],
              status=["x"])
    out.write("t", {"x": np.arange(70_000.0), "n": np.where(np.arange(70_000) % 7, np.arange(70_000.0), np.nan),
                    "s": np.where(np.arange(70_000) % 2, 1, 2), "note": [f"r{i}" for i in range(70_000)]},
              status={"x": np.arange(70_000) % 2})


@pytest.mark.parametrize("name", FORMATS)
def test_spec_equals_a_fresh_check_of_the_files(tmp_path, name):
    with ss.RecordingWriter(tmp_path / name, title="Mixed") as out:
        _mixed(out)
    spec = out.spec
    assert unchecked(spec).checked() == spec
    spec.verify()
    loaded = ss.load(tmp_path / (name if name.endswith(".h5") else "run.ssrec"))
    assert loaded == spec
    assert loaded.data_sha256() == spec.data_sha256()


def test_two_tables_spec_equals_a_fresh_check(tmp_path):
    with ss.RecordingWriter(tmp_path / "run.h5", hdf5=ss.Hdf5Options(compression="gzip", level=9)) as out:
        out.table("a", step="0.001", start="0", columns=[ss.Column("time", "double"), ss.Column("x", "double")])
        out.table("b", columns=[ss.Column("y", "integer")])
        out.write("a", {"x": np.ones(100_000)})
        out.write("b", {"y": [1, 2, 3]})
        out.table("c", columns=[ss.Column("z", "text")])    # declared late, never written: no rows
    assert unchecked(out.spec).checked() == out.spec
    assert [p.row_count for t in out.spec.tables for p in t.parts] == [100_000, 3, 0]
    with h5py.File(tmp_path / "run.h5") as f:
        assert f["a/x"].compression == "gzip" and f["a/x"].chunks == (ss.BLOCK_ROWS,)
        stored = json.loads(f["seriessource.json"][()])
    assert stored["tables"][0]["parts"][0]["arrays"]["x"]["file"] == {"kind": "self"}


def test_the_spec_is_ready_when_closed(tmp_path):
    out = ss.RecordingWriter(tmp_path / "run.h5")
    out.table("t", columns=[ss.Column("x", "double")])
    with pytest.raises(ValueError, match="closed"):
        out.spec
    out.close()
    assert out.spec.tables[0].parts[0].row_count == 0
    with pytest.raises(ValueError):
        out.write("t", {"x": [1.0]})
    with pytest.raises(ValueError, match="rollover"):
        out.template


def test_csv_holds_one_table_and_spec_is_beside_it(tmp_path):
    with ss.RecordingWriter(tmp_path / "run.csv", csv=ss.CsvOptions(units_row=True)) as out:
        out.table("t", columns=[ss.Column("x", "double", unit="mm")], status=["x"])
        with pytest.raises(ValueError, match="one table"):
            out.table("u", columns=[ss.Column("y", "double")])
        out.write("t", {"x": [1.5]})
    assert (tmp_path / "run.csv").read_text() == "x,x.status\nmm,\n1.5,0\n"
    saved = json.loads((tmp_path / "run.ssrec").read_text())
    assert saved["tables"][0]["parts"][0]["status"]["x"]["check"] == {"kind": "sameAs", "column": "x"}


def test_signing(tmp_path):
    seen = []

    def signer(digest):
        seen.append(digest)
        return {"keyId": "k", "signature": digest.hex()}

    with ss.RecordingWriter(tmp_path / "run.h5", sign=[signer]) as out:
        out.table("t", columns=[ss.Column("x", "double")])
        out.write("t", {"x": [1.0]})
    assert out.spec.signatures == ({"keyId": "k", "signature": seen[0].hex()},)
    assert out.spec.signing_digest() == seen[0]
    assert ss.load(tmp_path / "run.h5").signatures == out.spec.signatures


def test_load_of_an_hdf5_file_without_a_spec(tmp_path):
    with h5py.File(tmp_path / "plain.h5", "w") as f:
        f["x"] = [1.0]
    with pytest.raises(ss.SpecError, match="from_hdf5"):
        ss.load(tmp_path / "plain.h5")


def test_load_confined_reads_its_own_file(tmp_path):
    write(tmp_path / "run.h5", [ss.Column("x", "double")], {"x": [1.0]})
    spec = ss.load(tmp_path / "run.h5", confine=True)
    assert column(spec, "x").tolist() == [1.0]


# --- files appear whole -------------------------------------------------------------------


@pytest.mark.parametrize("name", FORMATS)
def test_a_failed_writer_leaves_nothing(tmp_path, name):
    with pytest.raises(RuntimeError):
        with ss.RecordingWriter(tmp_path / name) as out:
            out.table("t", columns=[ss.Column("x", "double")])
            out.write("t", {"x": np.arange(100_000.0)})
            assert any(n.endswith(".seriessource-tmp") for n in os.listdir(tmp_path))
            raise RuntimeError
    assert os.listdir(tmp_path) == []


def test_a_crashed_writers_temporary_file_is_removed(tmp_path):
    (tmp_path / ".old.h5.seriessource-tmp").write_bytes(b"half")
    write(tmp_path / "run.h5", [ss.Column("x", "double")], {"x": [1.0]})
    assert sorted(os.listdir(tmp_path)) == ["run.h5"]


def test_a_running_writers_temporary_file_is_kept(tmp_path):
    first = ss.RecordingWriter(tmp_path / "a.h5")
    first.table("t", columns=[ss.Column("x", "double")])
    first.write("t", {"x": [1.0]})
    write(tmp_path / "b.h5", [ss.Column("x", "double")], {"x": [1.0]})   # cleans the folder
    assert ".a.h5.seriessource-tmp" in os.listdir(tmp_path)
    second = ss.RecordingWriter(tmp_path / "a.h5")
    second.table("t", columns=[ss.Column("x", "double")])
    with pytest.raises(FileExistsError, match="another writer"):
        second.write("t", {"x": [1.0]})
    first.close()
    assert sorted(os.listdir(tmp_path)) == ["a.h5", "b.h5"]


def test_is_temporary_names_a_running_writers_files_and_nothing_it_keeps(tmp_path):
    first = ss.RecordingWriter(tmp_path / "a.h5")
    first.table("t", columns=[ss.Column("x", "double")])
    first.write("t", {"x": [1.0]})
    during = sorted(os.listdir(tmp_path))
    assert during == [".a.h5.seriessource-tmp", ".a.h5.seriessource-tmp.lock"]
    assert all(ss.is_temporary(name) for name in during)
    assert ss.is_temporary(tmp_path / during[0])
    first.close()
    from seriessource.files import create_temporary
    handle, part = create_temporary(str(tmp_path), "a.ssrec")
    os.close(handle)
    assert ss.is_temporary(part)
    os.unlink(part)
    for kept in [*os.listdir(tmp_path), "a.ssrec", "a.csv", ".hidden", ".seriessource-tmp", "x.part",
                 "a.h5.lock", ".a.h5.part"]:
        assert not ss.is_temporary(kept), kept


# --- rollover -----------------------------------------------------------------------------


def _rows(spec, name):
    return column(spec, name)


@pytest.mark.parametrize("fmt", ["hdf5", "csv"])
def test_rollover_then_a_template_scan_gives_the_same_rows(tmp_path, fmt):
    folder = tmp_path / "rig"
    values = np.arange(1000.0)
    with ss.RecordingWriter(folder, format=fmt, rollover=ss.EveryRows(300)) as out:
        out.table("t", step="1 ms", start="2026-12-18T09:00:00Z",
                  columns=[ss.Column("v", "double")], status=["v"])
        for start in range(0, 1000, 70):
            out.write("t", {"v": values[start:start + 70]})
    extension = ".h5" if fmt == "hdf5" else ".csv"
    assert sorted(n for n in os.listdir(folder) if n.endswith(extension)) == \
        [f"rig-{n:06d}{extension}" for n in range(4)]
    assert [p.row_count for p in out.spec.tables[0].parts] == [300, 300, 300, 100]
    assert [p.arrays["time"].start_row for p in out.spec.tables[0].parts] == [0, 300, 600, 900]
    scanned = out.template.scan()
    assert scanned == out.spec
    assert np.array_equal(_rows(scanned, "v"), values)
    with scanned.open() as recording:
        parts = list(recording.table_of("v").parts())
    assert [p.joins_previous for p in parts] == [False, True, True, True]
    # each file holds its own spec
    first = ss.load(folder / ("rig-000000" + (".h5" if fmt == "hdf5" else ".ssrec")))
    assert first.tables[0].parts[0].row_count == 300


def test_every_cuts_at_row_times_however_rows_arrive(tmp_path):
    t = np.datetime64("2026-12-18T09:59:58", "ns") + np.arange(0, 7_200_000_000_000, 700_000_000).astype(
        "timedelta64[ns]")
    counts = []
    for chunk in (len(t), 1000, 7):
        folder = tmp_path / f"by-{chunk}"
        with ss.RecordingWriter(folder, rollover=ss.Every("1 h")) as out:
            out.table("t", x="t", columns=[ss.Column("t", "datetime")])
            for start in range(0, len(t), chunk):
                out.write("t", {"t": t[start:start + chunk]})
        counts.append([p.row_count for p in out.spec.tables[0].parts])
        firsts = [column(ss.load(folder / n), "t")[0] for n in sorted(os.listdir(folder))]
        assert all(f >= np.datetime64("2026-12-18T10:00:00") for f in firsts[1:])
        assert all((f - np.datetime64("2026-12-18T00:00:00")) % np.timedelta64(1, "h") <
                   np.timedelta64(700, "ms") for f in firsts[1:])
        assert np.array_equal(column(out.template.scan(), "t"), t)
    assert counts[0] == counts[1] == counts[2]
    assert len(counts[0]) == 3


def test_every_with_an_exact_step(tmp_path):
    # 1/3 s steps from 0: rows 0..2 are in the first second, 3..5 in the next
    with ss.RecordingWriter(tmp_path / "f", rollover=ss.Every("1 s")) as out:
        out.table("t", step="1/3", start="0", x="t", columns=[ss.Column("t", "double", unit="s"),
                                                                     ss.Column("v", "integer")])
        out.write("t", {"v": np.arange(10)})
    assert [p.row_count for p in out.spec.tables[0].parts] == [3, 3, 3, 1]


def test_every_over_a_number_column(tmp_path):
    with ss.RecordingWriter(tmp_path / "f", rollover=ss.Every("1 s")) as out:
        out.table("t", x="t", columns=[ss.Column("t", "double", unit="ms")])
        out.write("t", {"t": np.array([500.0, 999.0, np.nextafter(1000.0, 0), 1000.0, 1999.0, 2000.0])})
    assert [p.row_count for p in out.spec.tables[0].parts] == [3, 2, 1]


def test_a_writer_started_again_continues_the_numbering(tmp_path):
    folder = tmp_path / "rig"
    for start in ("2026-12-18T09:00:00Z", "2026-12-18T10:00:00Z"):
        with ss.RecordingWriter(folder, rollover=ss.EveryRows(2), name="run-{n}") as out:
            out.table("t", step="1 s", start=start, columns=[ss.Column("v", "double")])
            out.write("t", {"v": [1.0, 2.0, 3.0]})
    assert sorted(os.listdir(folder)) == ["run-0.h5", "run-1.h5", "run-2.h5", "run-3.h5"]
    scanned = out.template.scan()
    assert [p.arrays["time"] for p in scanned.tables[0].parts] == \
        [ss.Range("2026-12-18T09:00:00Z", "1 s"), ss.Range("2026-12-18T09:00:00Z", "1 s", start_row=2),
         ss.Range("2026-12-18T10:00:00Z", "1 s"), ss.Range("2026-12-18T10:00:00Z", "1 s", start_row=2)]


def test_rollover_never_overwrites(tmp_path):
    folder = tmp_path / "rig"
    folder.mkdir()
    (folder / "rig-000000.h5").write_bytes(b"")
    with ss.RecordingWriter(folder, rollover=ss.EveryRows(2)) as out:
        out.table("t", columns=[ss.Column("v", "double")])
        out.write("t", {"v": [1.0]})
    assert sorted(os.listdir(folder)) == ["rig-000000.h5", "rig-000001.h5"]
    out = ss.RecordingWriter(folder, rollover=ss.EveryRows(2))
    out.table("t", columns=[ss.Column("v", "double")])
    (folder / "rig-000002.h5").write_bytes(b"")   # another process got there first
    with pytest.raises(FileExistsError):
        out.write("t", {"v": [1.0]})


def test_rollover_options_are_checked(tmp_path):
    with pytest.raises(ValueError, match="one table"):
        with ss.RecordingWriter(tmp_path / "f", rollover=ss.EveryRows(2)) as out:
            out.table("a", columns=[ss.Column("x", "double")])
            out.table("b", columns=[ss.Column("y", "double")])
    with pytest.raises(ValueError, match="a datetime, or numbers in a time unit"):
        ss.RecordingWriter(tmp_path / "f", rollover=ss.Every("1 h")).table("t", columns=[ss.Column("x", "double")])
    with pytest.raises(ValueError, match=r"\{n\}"):
        ss.RecordingWriter(tmp_path / "f", rollover=ss.EveryRows(2), name="run")
    with pytest.raises(ValueError, match="rollover"):
        ss.RecordingWriter(tmp_path / "f.h5", name="run-{n}")
    with pytest.raises(ValueError):
        ss.Every("0 s")


# --- partsFromFiles --------------------------------------------------------------------------


def _template(folder, **options):
    return ss.RecordingSpecTemplate(
        files=ss.Glob(folder / "f-*.h5"), parts_from_files=True, id="files",
        tables=[ss.TableTemplate("t", x="time", columns=[ss.Column("time", "datetime"),
                                                         ss.Column("v", "double", unit="N")])], **options)


def _file(folder, n, rows=3, start=None, column_name="v"):
    start = start or f"2026-12-18T{n:02d}:00:00Z"
    with ss.RecordingWriter(folder / f"f-{n}.h5") as out:
        out.table("t", step="1 s", start=start, columns=[ss.Column(column_name, "double")])
        out.write("t", {column_name: np.full(rows, float(n))})


def test_parts_from_files_json_round_trip_and_identity(tmp_path):
    template = _template(tmp_path, updates="append")
    template.save(tmp_path / "t.sstemplate")
    saved = json.loads((tmp_path / "t.sstemplate").read_text())
    assert saved["partsFromFiles"] is True
    assert "part" not in saved["tables"][0]
    assert ss.load_template(tmp_path / "t.sstemplate") == template
    assert template.template_sha256() != replace(template, parts_from_files=False, tables=[
        ss.TableTemplate("t", x="time", columns=template.tables[0].columns,
                         part=ss.Part({"time": ss.Range("2026-12-18T00:00:00Z", "1 s"),
                                       "v": ss.Hdf5(ss.FILE, "/t/v")}))]).template_sha256()
    with pytest.raises(ss.SpecError, match="no part"):
        replace(template, tables=[ss.TableTemplate("t", columns=template.tables[0].columns,
                                                   part=ss.Part({"time": ss.Range("2026-12-18T00:00:00Z", "1 s"),
                                                            "v": ss.Hdf5(ss.FILE, "/t/v")}), x="time")])
    with pytest.raises(ss.SpecError, match="each have a part"):
        replace(template, parts_from_files=False)


def test_parts_from_files_scanned_incrementally_equals_one_scan(tmp_path):
    template = _template(tmp_path, updates="append")
    rng = np.random.default_rng(5)
    previous = None
    for n in range(8):
        for _ in range(int(rng.integers(0, 3))):
            _file(tmp_path, n * 3 + _, rows=int(rng.integers(0, 5)))
        if not list(tmp_path.glob("f-*.h5")):
            continue
        previous = template.scan(since=previous) if previous is not None else template.scan()
        assert previous == template.scan()
    assert np.array_equal(column(previous, "v"), column(template.scan(), "v"))


def test_parts_from_files_follow_and_drop(tmp_path):
    template = _template(tmp_path, updates="append", drop="oldest")
    _file(tmp_path, 1)
    _file(tmp_path, 2)
    first = template.scan()
    _file(tmp_path, 3)
    os.unlink(tmp_path / "f-1.h5")
    later = template.scan(since=first)
    assert later.tables[0].first_position == 3
    assert later == replace(template.scan(), tables=[replace(later.tables[0])])
    with later.after(first).open() as recording:
        assert [p.positions for p in recording.table_of("v").parts()] == [(6, 9)]
    os.unlink(tmp_path / "f-3.h5")
    with pytest.raises(ss.RowsLostError):
        template.scan(since=later)


def test_parts_from_files_broken_promises(tmp_path):
    template = _template(tmp_path, updates="append")
    _file(tmp_path, 2)
    _file(tmp_path, 4)
    first = template.scan()
    _file(tmp_path, 3)                       # sorts before the last file read
    with pytest.raises(ss.SourceRewrittenError, match="sorts"):
        template.scan(since=first)
    os.unlink(tmp_path / "f-3.h5")
    os.unlink(tmp_path / "f-2.h5")            # dropped, but the template does not allow it
    with pytest.raises(ss.SourceRewrittenError, match="dropped"):
        template.scan(since=first)
    _file(tmp_path, 2, rows=1)               # rewritten
    with pytest.raises(ss.SourceRewrittenError):
        template.scan(since=first)

    none = _template(tmp_path)
    base = none.scan()
    _file(tmp_path, 5)
    with pytest.raises(ss.SourceChangedError):
        none.scan(since=base)
    os.unlink(tmp_path / "f-5.h5")
    assert none.scan(since=base) == base


def test_parts_from_files_refuses_other_files(tmp_path):
    template = _template(tmp_path)
    _file(tmp_path, 1, column_name="w")
    with pytest.raises(ss.SpecError, match="other columns"):
        template.scan()
    os.unlink(tmp_path / "f-1.h5")
    with ss.RecordingWriter(tmp_path / "f-1.h5") as out:   # elapsed seconds, not datetimes
        out.table("t", step="1", start="0", columns=[ss.Column("time", "double"), ss.Column("v", "double")])
        out.write("t", {"v": [1.0]})
    with pytest.raises(ss.SpecError, match="other columns"):
        template.scan()
    os.unlink(tmp_path / "f-1.h5")
    _file(tmp_path, 1)
    _file(tmp_path, 2, start="2026-12-18T01:00:01Z")   # overlaps f-1
    with pytest.raises(ss.SpecError, match="overlap"):
        template.scan()


def test_parts_from_files_over_ssrec_files_loaded_confined(tmp_path):
    for n in range(2):
        with ss.RecordingWriter(tmp_path / f"f-{n}.csv") as out:
            out.table("t", x="t", columns=[ss.Column("t", "datetime"), ss.Column("v", "double")])
            out.write("t", {"t": np.array([f"2026-01-0{n + 1}T00:00:00"], dtype="datetime64[ns]"), "v": [n]})
    template = ss.RecordingSpecTemplate(
        files=ss.Glob(tmp_path / "f-*.ssrec"), parts_from_files=True, id="files",
        tables=[ss.TableTemplate("t", x="t", columns=[ss.Column("t", "datetime"), ss.Column("v", "double")])])
    template.save(tmp_path / "files.sstemplate")
    loaded = ss.load_template(tmp_path / "files.sstemplate", confine=True)
    assert column(loaded.scan(), "v").tolist() == [0.0, 1.0]


def test_a_write_failing_after_its_first_block_leaves_nothing(tmp_path):
    values = np.arange(ss.BLOCK_ROWS + 10, dtype=object)
    values[-1] = "x"
    out = ss.RecordingWriter(tmp_path / "run.h5")
    out.table("t", columns=[ss.Column("v", "integer")])
    with pytest.raises(TypeError):
        out.write("t", {"v": values})
    assert os.listdir(tmp_path) == []
    with pytest.raises(ValueError, match="failed"):
        out.spec


@pytest.mark.parametrize("name", FORMATS)
def test_categories_round_trip(tmp_path, name):
    labelled = ss.Column("s", "category", categories={0: "idle", 3: "run"}, nullable=True)
    plain = ss.Column("p", "category")
    given = ["x", "y"] if name.endswith(".csv") else [7, 8]
    spec = write(tmp_path / name, [labelled, plain], {"s": ["run", None], "p": given})
    assert np.array_equal(column(spec, "s"), [3.0, np.nan], equal_nan=True)
    assert column(spec, "p").tolist() == given


@pytest.mark.parametrize("name", FORMATS)
def test_invalid_unicode_refused(tmp_path, name):
    with pytest.raises(ValueError, match="not valid Unicode"):
        write(tmp_path / name, [ss.Column("s", "text", nullable=True), ss.Column("n", "integer")],
              {"s": np.array(["\ud800"], dtype=object), "n": np.arange(1)})


# --- the x column ------------------------------------------------------------------------


def test_a_range_x_is_named_time_unless_that_clashes(tmp_path):
    with ss.RecordingWriter(tmp_path / "a.h5") as out:
        out.table("t", step="1 s", start="2026-12-18T09:00:00Z", columns=[ss.Column("v", "double")])
        out.write("t", {"v": [1.0, 2.0]})
    table = out.spec.tables[0]
    assert table.x == "time" and table.columns["time"].dtype == "datetime"
    assert column(out.spec, "time").tolist() == np.array(["2026-12-18T09:00:00", "2026-12-18T09:00:01"],
                                                        dtype="datetime64[ns]").tolist()
    with ss.RecordingWriter(tmp_path / "b.h5") as out:  # a declared column of that name is the range's
        out.table("t", step=1, start=0, columns=[ss.Column("time", "double"), ss.Column("v", "double")])
        out.write("t", {"v": [1.0, 2.0]})
    assert column(out.spec, "time").tolist() == [0.0, 1.0]
    with pytest.raises(ss.SpecError, match="declare the x column"):
        ss.RecordingWriter(tmp_path / "d.h5").table("t", step=1, start=0, columns=[ss.Column("v", "double")])
    with ss.RecordingWriter(tmp_path / "c.h5") as out:
        out.table("t", step="1 month", start="2024-01", x="month", columns=[ss.Column("v", "double")])
        out.write("t", {"v": [1.0, 2.0]})
    assert out.spec.tables[0].columns["month"].dtype == "calendarPeriod"


@pytest.mark.parametrize("start, step", [("0 s", "1 ms"), ("5 ms", "1 ms"), ("2026-12-18T09:00:00Z", "1 ms"),
                                         ("2024-03-30", "1 day")])
def test_a_range_x_makes_the_column_the_helpers_make(tmp_path, start, step):
    np.save(tmp_path / "v.npy", np.arange(3.0))
    helped = ss.from_npy(tmp_path / "v.npy", step=step, start=start).tables[0]
    with ss.RecordingWriter(tmp_path / "a.h5") as out:
        out.table("t", step=step, start=start, x=helped.x, columns=[ss.Column("v", "double")])
        out.write("t", {"v": [1.0, 2.0, 3.0]})
    written = out.spec.tables[0]
    assert written.columns[helped.x] == helped.columns[helped.x]
    assert written.parts[0].arrays[helped.x] == helped.parts[0].arrays[helped.x]
    assert column(out.spec, helped.x).tolist() == column(ss.from_npy(tmp_path / "v.npy", step=step, start=start)
                                                         .checked(), helped.x).tolist()


@pytest.mark.parametrize("start", ["2026-12-18", "0"])
def test_a_range_of_durations_from_a_start_that_is_not_one_says_so(tmp_path, start):
    for make in (lambda: ss.RecordingWriter(tmp_path / "a.h5").table("t", step="1 h", start=start,
                                                                      columns=[ss.Column("v", "double")]),
                 lambda: ss.from_npy(tmp_path / "v.npy", step="1 h", start=start)):
        np.save(tmp_path / "v.npy", np.arange(3.0))
        with pytest.raises(ss.SpecError, match="a moment .* or an elapsed time"):
            make()


def test_a_range_in_json(tmp_path):
    np.save(tmp_path / "v.npy", np.arange(3.0))
    spec = ss.RecordingSpec("r", tables=[ss.Table("t", columns=[ss.Column("time", "double", unit="s"), ss.Column("v", "double")],
                                           parts=[ss.Part({"time": ss.Range("0", "0.5", start_row=7),
                                                     "v": ss.Npy(tmp_path / "v.npy")})], x="time", gap_over="2")])
    spec.save(tmp_path / "r.ssrec")
    saved = json.loads((tmp_path / "r.ssrec").read_text())["tables"][0]
    assert saved["x"] == "time" and saved["gapOver"] == "2"
    assert saved["parts"][0]["arrays"]["time"] == {"kind": "range", "start": "0", "step": "0.5", "startRow": 7}
    assert ss.load(tmp_path / "r.ssrec") == spec
    saved["parts"][0]["status"] = {"v": {"kind": "range", "start": "0", "step": "1"}}
    doc = json.loads((tmp_path / "r.ssrec").read_text())
    doc["tables"][0] = saved
    (tmp_path / "bad.ssrec").write_text(json.dumps(doc))
    with pytest.raises(ss.SpecError, match="range"):
        ss.load(tmp_path / "bad.ssrec")


# --- several parts of a table (out.part) --------------------------------------------------


def test_parts_each_with_their_own_x(tmp_path):
    """A range part, a stored part, then a range part again, over more than one block."""
    first = np.arange(70_000.0)
    stored = np.array(["2026-12-18T10:00:00", "2026-12-18T10:00:00.5", "2026-12-18T10:00:03"], dtype="datetime64[ns]")
    with ss.RecordingWriter(tmp_path / "run.h5") as out:
        out.table("t", step="1 ms", start="2026-12-18T09:00:00Z", columns=[ss.Column("v", "double")],
                  status=["v"])
        out.write("t", {"v": first})
        out.part("t")
        out.write("t", {"time": stored, "v": [1.0, 2.0, 3.0]}, status={"v": [0, 1, 0]})
        out.part("t", step="1 s", start="2026-12-18T11:00:05Z")
        out.write("t", {"v": [7.0, 8.0]})
    spec = out.spec
    # Each part is an extent of the datasets, and its check is what a fresh check of that extent gives.
    bare = replace(spec, tables=[replace(t, parts=[replace(p, row_count=None, arrays={
        k: v if isinstance(v, ss.Range) else replace(v, check=None) for k, v in p.arrays.items()},
        status={k: replace(v, check=None) for k, v in p.status.items()}) for p in t.parts]) for t in spec.tables])
    assert bare.checked() == spec
    spec.verify()
    assert ss.load(tmp_path / "run.h5") == spec
    parts = spec.tables[0].parts
    assert [p.row_count for p in parts] == [70_000, 3, 2]
    assert isinstance(parts[0].arrays["time"], ss.Range) and isinstance(parts[2].arrays["time"], ss.Range)
    assert parts[1].arrays["time"].rows == (0, 3)
    assert [p.arrays["v"].rows for p in parts] == [(0, 70_000), (70_000, 70_003), (70_003, 70_005)]
    assert parts[1].arrays["v"].check.first_block == 1 and len(parts[0].arrays["v"].check.blocks) == 2
    assert column(spec, "v").tolist() == [*first, 1.0, 2.0, 3.0, 7.0, 8.0]
    times = column(spec, "time")
    assert times[70_000:70_003].tolist() == stored.tolist()
    assert times[-2:].tolist() == np.array(["2026-12-18T11:00:05", "2026-12-18T11:00:06"], dtype="datetime64[ns]").tolist()
    with spec.open() as recording:
        readers = list(recording.tables["t"].parts())
        assert [p.joins_previous for p in readers] == [False, True, False]
        assert readers[1].status["v"].read(0, 3).tolist() == [0, 1, 0]
        assert readers[2].status["v"].read(0, 2).tolist() == [0, 0]


def test_parts_are_refused_where_they_cannot_be_written(tmp_path):
    with ss.RecordingWriter(tmp_path / "run.h5") as out:
        out.table("t", step="1", start="0", columns=[ss.Column("time", "double"), ss.Column("v", "double")])
        out.table("rows", columns=[ss.Column("w", "double")])
        with pytest.raises(ValueError, match="no rows"):
            out.part("t", step="1", start="10")
        out.write("t", {"v": [1.0]})
        out.write("rows", {"w": [1.0]})
        with pytest.raises(ValueError, match="no x column"):
            out.part("rows", step="1", start="0")
        with pytest.raises(TypeError):
            out.part("t", x="time")
        with pytest.raises(ss.SpecError):
            out.part("t", step="1 s", start="2026-12-18T09:00:00Z")  # a moment for a column of numbers
        out.part("rows")
        out.write("rows", {"w": [2.0]})
    assert [p.row_count for p in out.spec.tables[1].parts] == [1, 1]
    assert out.spec.tables[0].parts[0].row_count == 1
    for options in ({"path": tmp_path / "a.csv"}, {"path": tmp_path / "rolled", "rollover": ss.EveryRows(2)}):
        writer = ss.RecordingWriter(options.pop("path"), **options)
        writer.table("t", columns=[ss.Column("v", "double")])
        writer.write("t", {"v": [1.0]})
        with pytest.raises(ValueError, match="one HDF5 file"):
            writer.part("t")
        writer.close()


def test_parts_that_overlap_leave_no_file(tmp_path):
    out = ss.RecordingWriter(tmp_path / "run.h5")
    out.table("t", step="1", start="0", columns=[ss.Column("time", "double"), ss.Column("v", "double")])
    out.write("t", {"v": [1.0, 2.0]})
    out.part("t", step="1", start="1")
    out.write("t", {"v": [3.0]})
    with pytest.raises(ss.SpecError, match="overlap|before"):
        out.close()
    assert list(tmp_path.iterdir()) == []


def test_the_writer_and_the_spec_raise_one_class_for_one_rule(tmp_path):
    columns = [ss.Column("x", "double")]
    with pytest.raises(ss.SpecError, match="unique across a recording"):
        ss.RecordingSpec("r", tables=[ss.Table("a", columns=columns), ss.Table("b", columns=columns)])
    out = ss.RecordingWriter(tmp_path / "a.h5")
    out.table("a", columns=columns)
    with pytest.raises(ss.SpecError, match="unique across a recording"):
        out.table("b", columns=columns)
    with pytest.raises(ss.SpecError, match="declared twice"):
        out.table("a", columns=[ss.Column("y", "double")])
    with pytest.raises(ValueError, match="no table"):  # the writer used wrongly: a ValueError
        out.write("c", {"x": [1.0]})
