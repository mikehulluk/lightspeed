"""`files()` and `relocated()`, `ss.bundle`,
a part's x (`PartReader.x`), `error.array`, `Table.array_identity`, ranges
taking Python and numpy values, and `write_json_atomic`'s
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
from seriessource.ranges import Period, parse_period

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
    csv = lambda name: ss.Csv(folder / "trial.csv", name)
    spec = ss.RecordingSpec("mixed", tables=[
        ss.Table("csv", columns=[ss.Column("time", "double", unit="ms"), ss.Column("a", "double"),
                         ss.Column("b", "integer")],
                 parts=[ss.Part({"time": ss.Range("0", "1"), "a": csv("a"), "b": csv("b")})], x="time"),
        ss.Table("npy", columns=[ss.Column("ms", "double", unit="ms"), ss.Column("ramp", "double")],
                 parts=[ss.Part({"ms": ss.Range("0", "1"), "ramp": ss.Npy(folder / "ramp.npy", rows=(1000, 70_000))})],
                 x="ms"),
        ss.Table("raw", columns=[ss.Column("x", "integer"), ss.Column("y", "double")],
                 parts=[ss.Part({"x": ss.Raw(folder / "pairs.bin", "<i2", stride=10, rows=(0, 69_000)),
                           "y": ss.Raw(folder / "pairs.bin", "<f8", offset=2, stride=10, rows=(1000, 70_000))})]),
        ss.Table("h5", columns=[ss.Column("g", "double"), ss.Column("f", "integer"), ss.Column("n", "text")],
                 parts=[ss.Part({"g": ss.Hdf5(folder / "run.h5", "/grid", column=1, rows=(0, 66_000)),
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
                    out[(table.name, part.number, name)] = source.read(0, source.length)
    return out


# --------------------------------------------------------------- files() and relocated()


def test_files_lists_local_files_once_in_order(tmp_path):
    spec = _mixed(tmp_path / "src")
    names = [os.path.basename(p) for p in spec.files()]
    assert names == ["trial.csv", "ramp.npy", "pairs.bin", "run.h5"]
    assert all(os.path.isabs(p) for p in spec.files())


def test_files_leaves_out_urls_and_refuses_an_unknown_self(tmp_path):
    url = ss.Url("https://example.org/r.npy", "0" * 64, 10)
    spec = ss.RecordingSpec("u", tables=[ss.Table("t", columns=[ss.Column("r", "double")],
                                           parts=[ss.Part({"r": ss.Npy(url)})])])
    assert spec.files() == [] and spec.urls() == [url]
    selfish = ss.RecordingSpec("s", tables=[ss.Table("t", columns=[ss.Column("r", "double")],
                                              parts=[ss.Part({"r": ss.Hdf5(ss.SELF, "/r")})])])
    with pytest.raises(ss.SpecError, match="file holding the spec"):
        selfish.files()


def test_files_names_a_writers_own_file_once_loaded(tmp_path):
    path = tmp_path / "w.h5"
    with ss.RecordingWriter(path, id="w") as writer:
        writer.table("w", step="1", start="0", x="t", columns=[ss.Column("t", "double"), ss.Column("x", "double")])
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
    assert moved.data_sha256() == spec.data_sha256()
    assert moved.content_sha256() == spec.content_sha256()
    moved.checked()  # every block still matches
    with pytest.raises(ss.SpecError, match="not a file this spec reads"):
        spec.relocated({tmp_path / "nothing.csv": tmp_path / "x.csv"})


def test_relocated_with_an_empty_mapping_is_the_same_spec(tmp_path):
    spec = _mixed(tmp_path / "src")
    assert spec.relocated({}) == spec


# --------------------------------------------------------------- bundle


def test_bundle_copies_each_file_once_up_to_its_extent(tmp_path):
    spec = _mixed(tmp_path / "src")
    with open(tmp_path / "src" / "trial.csv", "a") as handle:  # appended after the check: not copied
        handle.write("99,1,2\n")
    out = tmp_path / "out"
    bundled = ss.bundle(spec, out, out / "mixed.ssrec")
    # each copy is named after the document: mixed.<its source's extension>
    assert sorted(os.listdir(out)) == ["mixed.bin", "mixed.csv", "mixed.h5", "mixed.npy", "mixed.ssrec"]
    csv = spec.tables[0].parts[0].arrays["a"]
    assert os.path.getsize(out / "mixed.csv") == csv.byte_range[1]
    assert os.path.getsize(out / "mixed.bin") == 69_999 * 10 + 2 + 8  # y's extent reaches furthest
    assert np.load(out / "mixed.npy").shape == (70_000,) and np.load(out / "mixed.npy").dtype == np.dtype(">f4")
    with h5py.File(out / "mixed.h5") as f:
        assert sorted(f) == ["grid", "names", "rec"]  # only what the spec reads
        assert f["grid"].shape == (66_000, 3) and f["rec"].shape == (66_000,)
    assert bundled.data_sha256() == spec.data_sha256()
    assert bundled.content_sha256() == spec.content_sha256()
    assert all(os.path.dirname(p) == str(out) for p in bundled.files())
    loaded = ss.load(out / "mixed.ssrec", confine=True)
    assert loaded == bundled
    saved = json.loads((out / "mixed.ssrec").read_text())
    assert saved["tables"][0]["parts"][0]["arrays"]["a"]["file"] == {"kind": "path", "path": "mixed.csv"}
    before, after = _values(spec), _values(loaded)
    assert before.keys() == after.keys()
    for key in before:
        np.testing.assert_array_equal(before[key], after[key])


def test_bundle_refuses_an_unchecked_spec(tmp_path):
    spec = ss.from_csv(_csv(tmp_path / 't.csv'), x='t', columns=[ss.Column('t', 'double', unit='s')])
    with pytest.raises(ss.SpecError, match="spec.checked"):
        ss.bundle(spec, tmp_path / "out", tmp_path / "out" / "t.ssrec")
    assert not (tmp_path / "out").exists()


def test_a_changed_source_raises_and_leaves_nothing(tmp_path):
    spec = _mixed(tmp_path / "src")
    ramp = np.load(tmp_path / "src" / "ramp.npy")
    ramp[139_999] = -1  # past the extent: not copied, so no matter
    np.save(tmp_path / "src" / "ramp.npy", ramp)
    ss.bundle(spec, tmp_path / "fine", tmp_path / "fine" / "mixed.ssrec")
    ramp[66_000] = -1  # in block 1
    np.save(tmp_path / "src" / "ramp.npy", ramp)
    out = tmp_path / "out"
    with pytest.raises(ss.SourceChangedError, match="ramp.npy.*nothing was bundled") as caught:
        ss.bundle(spec, out, out / "mixed.ssrec")
    assert caught.value.block == 1
    assert os.listdir(out) == []


def test_two_sources_of_one_name_get_distinct_names(tmp_path):
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        np.save(tmp_path / sub / "x.npy", np.arange(5.0) + (sub == "b"))
    spec = ss.RecordingSpec("two", tables=[ss.Table("t", columns=[ss.Column("p", "double"), ss.Column("q", "double")],
                                             parts=[ss.Part({"p": ss.Npy(tmp_path / "a" / "x.npy"),
                                                       "q": ss.Npy(tmp_path / "b" / "x.npy")})])]).checked()
    bundled = ss.bundle(spec, tmp_path / "out", tmp_path / "out" / "two.ssrec")
    assert [os.path.basename(p) for p in bundled.files()] == ["two.npy", "two-2.npy"]
    np.testing.assert_array_equal(np.load(tmp_path / "out" / "two-2.npy"), np.arange(5.0) + 1)


def test_bundle_overwrites_nothing(tmp_path):
    spec = ss.from_npy(_save(tmp_path / "r.npy"), step="1 s").checked()
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "r.npy").write_bytes(b"mine")
    with pytest.raises(FileExistsError, match="overwrite=True"):
        ss.bundle(spec, tmp_path / "out", tmp_path / "out" / "r.ssrec")
    assert (tmp_path / "out" / "r.npy").read_bytes() == b"mine"
    assert os.listdir(tmp_path / "out") == ["r.npy"]
    ss.bundle(spec, tmp_path / "out", tmp_path / "out" / "r.ssrec", overwrite=True)
    assert np.load(tmp_path / "out" / "r.npy").tolist() == np.arange(10.0).tolist()


def test_bundle_refuses_a_stem_with_folders(tmp_path):
    spec = ss.from_npy(_save(tmp_path / "r.npy"), step="1 s").checked()
    with pytest.raises(ss.SpecError, match="ending in .ssrec"):
        ss.bundle(spec, tmp_path / "out", tmp_path / "out" / "a.json")


def test_bundle_copies_a_downloaded_url_and_refuses_one_not_downloaded(tmp_path):
    local = _save(tmp_path / "r.npy")
    data = local.read_bytes()
    url = ss.Url("https://data.example.org/runs/r%20one.npy", hashlib.sha256(data).hexdigest(), len(data))
    checked_local = ss.Npy(local).checked()
    spec = ss.RecordingSpec("u", tables=[ss.Table("t", columns=[ss.Column("r", "double")],
                                           parts=[ss.Part({"r": ss.Npy(url, rows=checked_local.rows,
                                                                 check=checked_local.check)})])])
    with pytest.raises(ss.NotDownloaded):
        ss.bundle(spec, tmp_path / "out", tmp_path / "out" / "u.ssrec")
    assert not (tmp_path / "out").exists()
    folder = ss.downloads.folder()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / url.sha256).write_bytes(data)
    assert url.downloaded()
    bundled = ss.bundle(spec, tmp_path / "out", tmp_path / "out" / "u.ssrec")
    assert [os.path.basename(p) for p in bundled.files()] == ["u.npy"]
    assert bundled.content_sha256() == spec.content_sha256()
    np.testing.assert_array_equal(np.load(tmp_path / "out" / "u.npy"), np.arange(10.0))
    both = ss.RecordingSpec("both", tables=[*spec.tables, ss.Table("l", columns=[ss.Column("l", "double")],
                                                                  parts=[ss.Part({"l": checked_local})])])
    with pytest.raises(ss.SpecError, match="both downloads"):
        ss.bundle(both, tmp_path / "out2", tmp_path / "out2" / "both.ssrec")


def test_bundle_of_a_writers_own_file(tmp_path):
    path = tmp_path / "w.h5"
    with ss.RecordingWriter(path, id="w") as writer:
        writer.table("w", step="1", start="0", x="t", columns=[ss.Column("t", "double"), ss.Column("x", "double")])
        writer.write("w", {"x": np.arange(5.0)})
    spec = ss.load(path)
    bundled = ss.bundle(spec, tmp_path / "out", tmp_path / "out" / "w.ssrec")
    assert sorted(os.listdir(tmp_path / "out")) == ["w.h5", "w.ssrec"]
    assert bundled.data_sha256() == spec.data_sha256()
    np.testing.assert_array_equal(_values(ss.load(tmp_path / "out" / "w.ssrec"))[("w", 0, "x")], np.arange(5.0))


# --------------------------------------------------------------- a part's x


def _xs(column, parts, x="t", start=0, stop=None):
    """The x values of every part of a one-table spec: parts are (Range or
    None for stored, row count)."""
    arrays = []
    for n, (array, rows) in enumerate(parts):
        arrays.append(ss.Part({"t": array, "v": ss.Npy(_npys_at(n, rows))}))
    table = ss.Table("t", columns=[column, ss.Column("v", "double")], parts=arrays, x=x)
    with ss.RecordingSpec("i", tables=[table]).open() as recording:
        return [part.x.read(start, part.row_count if stop is None else stop)
                if part.x.dtype != "text" else part.x.read(start, part.row_count)
                for part in recording.tables["t"].parts()]


_FOLDER = []


def _npys_at(n, rows):
    path = _FOLDER[0] / f"v{n}.npy"
    np.save(path, np.arange(rows, dtype=np.float64))
    return path


@pytest.fixture(autouse=True)
def _folder(tmp_path):
    _FOLDER[:] = [tmp_path]


def test_a_tables_without_x_has_no_part_x(tmp_path):
    a, b = _npys(tmp_path, 4, 3)
    table = ss.Table("t", columns=[ss.Column("v", "double")], parts=[ss.Part({"v": ss.Npy(a)}), ss.Part({"v": ss.Npy(b)})])
    with ss.RecordingSpec("i", tables=[table]).open() as recording:
        assert [p.x for p in recording.tables["t"].parts()] == [None, None]


def test_range_values_of_each_type():
    (ints,) = _xs(ss.Column("t", "integer"), [(ss.Range(-5, 3), 4)])
    assert ints.dtype == np.int64 and ints.tolist() == [-5, -2, 1, 4]
    (floats,) = _xs(ss.Column("t", "double"), [(ss.Range("0.1", "1/3"), 4)])
    assert floats.tolist() == [float(Fraction(1, 10) + n * Fraction(1, 3)) for n in range(4)]
    (moments,) = _xs(ss.Column("t", "datetime"), [(ss.Range("2026-12-18T09:00:00Z", "1/3 s"), 4)])
    assert moments.dtype == np.dtype("datetime64[ns]")
    assert moments.tolist() == np.array(["2026-12-18T09:00:00", "2026-12-18T09:00:00.333333333",
                                         "2026-12-18T09:00:00.666666667", "2026-12-18T09:00:01"],
                                        dtype="datetime64[ns]").tolist()
    (elapsed,) = _xs(ss.Column("t", "double", unit="ms"), [(ss.Range("-2", "0.25"), 4)])
    assert elapsed.tolist() == [-2.0, -1.75, -1.5, -1.25]


def test_range_values_by_start_row_and_a_range():
    column = ss.Column("t", "datetime")
    start = "2026-01-01T00:00:00Z"
    parts = [(ss.Range(start, "1 s"), 4), (ss.Range(start, "1 s", start_row=10), 5)]
    table = ss.Table("t", columns=[column, ss.Column("v", "double")],
                     parts=[ss.Part({"t": r, "v": ss.Npy(_npys_at(n, rows))}) for n, (r, rows) in enumerate(parts)], x="t")
    with ss.RecordingSpec("i", tables=[table]).open() as recording:
        second = list(recording.tables["t"].parts())[1]
        assert second.x.start == Fraction(1767225610) and second.x.step == 1
        assert second.x.read(1, 3).tolist() == np.array(["2026-01-01T00:00:11", "2026-01-01T00:00:12"],
                                                              dtype="datetime64[ns]").tolist()
        assert second.x.read(5, 5).size == 0
        with pytest.raises(IndexError):
            second.x.read(2, 6)
        with pytest.raises(IndexError):
            second.x.read(3, 2)


@pytest.mark.parametrize(("start", "step"), [("2019-12-30", "3 day"), ("2020-W51", "1 week"), ("2015-W52", "2 week"),
                                             ("1999-11", "5 month"), ("2023-Q3", "1 quarter"), ("0998", "1 year")])
def test_a_calendar_range_is_its_periods(start, step):
    (values,) = _xs(ss.Column("t", "calendarPeriod"), [(ss.Range(start, step), 120)])
    first = parse_period(start, "start")
    count = int(step.split()[0])
    assert list(values) == [str(Period(first.kind, first.ordinal + row * count)) for row in range(120)]


def test_a_date_range_reads_as_dates():
    (days,) = _xs(ss.Column("t", "date"), [(ss.Range("2024-02-28", "1 day"), 3)])
    assert days.dtype == np.dtype("datetime64[D]") and days.astype(str).tolist() == [
        "2024-02-28", "2024-02-29", "2024-03-01"]
    (months,) = _xs(ss.Column("t", "date", unit="month"), [(ss.Range("2024-11", "1 month"), 3)])
    assert months.astype(str).tolist() == ["2024-11-01", "2024-12-01", "2025-01-01"]


def test_a_stored_x_is_its_column(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("time,v\n2026-01-01T00:00:00Z,1\n2026-01-01T00:00:01.5Z,2\n")
    spec = ss.from_csv(path, x='time', columns=[ss.Column('time', 'datetime')])
    with spec.open() as recording:
        (part,) = recording.tables[spec.tables[0].name].parts()
        values = part.x.read(0, 2)
        assert values.dtype == np.dtype("datetime64[ns]")
        assert values.tolist() == np.array(["2026-01-01T00:00:00", "2026-01-01T00:00:01.5"],
                                           dtype="datetime64[ns]").tolist()
    path.write_text("t,v\n0,1\n2.5,2\n")
    spec = ss.from_csv(path, x='t', columns=[ss.Column('t', 'double', unit='ms')])
    with spec.open() as recording:
        (part,) = recording.tables[spec.tables[0].name].parts()
        assert part.x.read(0, 2).tolist() == [0.0, 2.5]
    spec = ss.from_csv(path, x='t', origin='2026-01-01T00:00:00Z', columns=[ss.Column('t', 'double', unit='s')])
    assert spec.tables[0].columns["t"].dtype == "datetime"
    with spec.open() as recording:
        (part,) = recording.tables[spec.tables[0].name].parts()
        assert part.x.read(0, 2).tolist() == np.array(["2026-01-01T00:00:00", "2026-01-01T00:00:02.5"],
                                                            dtype="datetime64[ns]").tolist()


def test_a_moment_beyond_datetime64_raises():
    with pytest.raises(ss.Error, match="1678 to 2262"):
        _xs(ss.Column("t", "datetime"), [(ss.Range("2262-04-11T23:47:16Z", "1 s"), 3)])


# --------------------------------------------------------------- error.array


def test_every_error_carries_its_array(tmp_path):
    assert ss.Error("x").array is None and ss.SpecError("x").array is None
    (path,) = _npys(tmp_path, 70_000)
    spec = ss.from_npy(path, step="1 s").checked()
    array = spec.tables[0].parts[0].arrays["p0"]
    os.unlink(path)
    with spec.open() as recording:
        (part,) = recording.tables[spec.tables[0].name].parts()
        with pytest.raises(ss.SourceMissingError) as caught:
            part.arrays["p0"]
        assert caught.value.array == array
    np.save(path, np.arange(70_000, dtype=np.float64) + (np.arange(70_000) == 69_000))
    with spec.open() as recording:
        (part,) = recording.tables[spec.tables[0].name].parts()
        source = part.arrays["p0"]
        assert source.array == array
        source.read(0, 10)
        with pytest.raises(ss.SourceChangedError) as caught:
            source.read(68_000, 70_000)
        assert caught.value.array == array and caught.value.block == 1


def test_a_check_of_values_carries_its_array(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("v,s\n1,0\n2,7\n")
    spec = ss.from_csv(path, step='1 s', status={'v': 's'}, codes=ss.VALID_ABSENT)
    with spec.open() as recording:
        (part,) = recording.tables[spec.tables[0].name].parts()
        with pytest.raises(ss.SourceChangedError, match="not declared") as caught:
            part.status["v"].read(0, 2)
        assert caught.value.array == spec.tables[0].parts[0].status["v"]


# --------------------------------------------------------------- array_identity


def test_array_identity_is_the_identity_level_2_reads(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("v,c,s\n1,2,0\n2,3,1\n")
    spec = ss.from_csv(path, step='1 s', status={'v': 's'}, codes=ss.VALID_ABSENT, columns=[ss.Column('c', 'category', categories={2: 'two', 3: 'three'})]).checked()
    table = spec.tables[0]
    parts = spec._identity_json()["tables"][0]["parts"][0]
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


# --------------------------------------------------------------- ranges from Python values


def test_ranges_take_datetimes_and_timedeltas():
    moment = dt.datetime(2026, 12, 18, 10, 0, 0, 250_000, tzinfo=dt.timezone(dt.timedelta(hours=1)))
    assert ss.Range(moment, dt.timedelta(milliseconds=1)).to_json() == {
        "kind": "range", "start": "2026-12-18T09:00:00.25Z", "step": "1 ms"}
    assert ss.Range(np.datetime64("2026-12-18T09:00:00.000000001"), np.timedelta64(90, "s")).to_json() == {
        "kind": "range", "start": "2026-12-18T09:00:00.000000001Z", "step": "90 s"}
    assert ss.Range(np.datetime64("2026-12-01T00"), np.timedelta64(2, "h")).start == "2026-12-01T00:00:00Z"
    assert ss.Range(0, np.timedelta64(1, "ps")).step == "1/1000000000000 s"


def test_a_naive_datetime_and_a_duration_start_are_refused():
    with pytest.raises(ss.SpecError, match="give it a tz"):
        ss.Range(dt.datetime(2026, 1, 1), "1 s")
    with pytest.raises(ss.SpecError, match="the duration"):
        ss.Range(dt.timedelta(seconds=-3), "1 s")
    with pytest.raises(ss.SpecError, match="fixed length"):
        ss.Range(0, np.timedelta64(1, "M"))
    with pytest.raises(ss.SpecError, match="NaT"):
        ss.Range(np.datetime64("NaT"), "1 s")
    with pytest.raises(ss.SpecError, match="nanoseconds"):
        ss.Range(np.datetime64("2026-01-01T00:00:00.000000000001"), "1 s")


def test_calendar_ranges_take_dates():
    assert ss.Range(dt.date(2024, 4, 1), "1 quarter").start == "2024-Q2"
    assert ss.Range(dt.date(2024, 1, 15), "1 day").start == "2024-01-15"
    assert ss.Range(dt.date(2024, 12, 30), "1 week").start == "2025-W01"
    assert ss.Range(np.datetime64("2024-03-01"), "2 month").start == "2024-03"
    assert ss.Range(dt.date(2024, 1, 1), "1 year").start == "2024"
    with pytest.raises(ss.SpecError, match="not the first day of a month"):
        ss.Range(dt.date(2024, 1, 2), "1 month")


@pytest.mark.parametrize(("value", "text"), [
    (0.1, "0.1"), (1e-05, "0.00001"), (1e20, "100000000000000000000"), (2.5, "2.5"), (-0.0, "0"), (3, "3"),
    (np.float32(0.1), "0.1"), (Fraction(1, 8), "0.125"), (Fraction(1, 3), "1/3"), (Fraction(-7, 2), "-3.5"),
    (decimal.Decimal("1.50"), "1.5"), (np.int64(4), "4"), (5e-324, None)])
def test_ranges_take_numbers_exactly(value, text):
    x = ss.Range(value, value if value > 0 else 1)
    if text is not None:
        assert x.start == text
    if isinstance(value, float):
        assert float(Fraction(x.start)) == value


def test_ranges_refuse_what_is_not_finite():
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ss.SpecError, match="finite"):
            ss.Range(0, bad)


def test_a_part_range_is_checked_against_its_column(tmp_path):
    a, b = _npys(tmp_path, 3, 3)
    columns = [ss.Column("t", "datetime"), ss.Column("v", "double")]
    time = ss.Table("t", columns=columns,
                    parts=[ss.Part({"t": ss.Range(dt.datetime(2026, 1, 1, tzinfo=UTC), dt.timedelta(seconds=1)),
                              "v": ss.Npy(a)}),
                     ss.Part({"t": ss.Range(np.datetime64("2026-01-01T00:01:00"), "1 s"), "v": ss.Npy(b)})], x="t")
    assert time.to_json()["parts"][1]["arrays"]["t"] == {"kind": "range", "start": "2026-01-01T00:01:00Z",
                                                         "step": "1 s"}
    with pytest.raises(ss.SpecError, match="is a moment"):
        ss.Table("t", columns=columns, parts=[ss.Part({"t": ss.Range(10.25, "1 s"), "v": ss.Npy(a)})], x="t")
    with pytest.raises(ss.SpecError, match="a number and a unit"):
        ss.Table("t", columns=columns, parts=[ss.Part({"t": ss.Range("2026-01-01T00:00:00Z", 0.5), "v": ss.Npy(a)})], x="t")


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


def test_bundle_writes_its_document_where_it_is_told(tmp_path):
    spec = ss.from_npy(_save(tmp_path / "r.npy"), step="1 s").checked()
    bundled = ss.bundle(spec, tmp_path / "out" / "files", tmp_path / "out" / "r.ssrec")
    assert sorted(os.listdir(tmp_path / "out")) == ["files", "r.ssrec"]
    assert os.listdir(tmp_path / "out" / "files") == ["r.npy"]
    assert '"path": "files/r.npy"' in (tmp_path / "out" / "r.ssrec").read_text()
    assert ss.load(tmp_path / "out" / "r.ssrec") == bundled
    with pytest.raises(FileExistsError, match="already exists"):
        ss.bundle(spec, tmp_path / "again", tmp_path / "out" / "r.ssrec")
    assert not (tmp_path / "again").exists()


def test_relocated_moves_a_file_to_a_url(tmp_path):
    spec = ss.from_npy(_save(tmp_path / "r.npy"), step="1 s").checked()
    url = ss.Url.of_file("https://data.example.org/r.npy", tmp_path / "r.npy")
    assert url.size_bytes == (tmp_path / "r.npy").stat().st_size
    remote = spec.relocated({tmp_path / "r.npy": url})
    assert remote.urls() == [url] and remote.data_sha256() == spec.data_sha256()
