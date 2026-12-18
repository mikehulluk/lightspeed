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


# --------------------------------------------------------------- files() and relocated()


def test_files_lists_local_files_once_in_order(tmp_path):
    spec = _mixed(tmp_path / "src")
    names = [os.path.basename(p) for p in spec.files()]
    assert names == ["trial.csv", "ramp.npy", "pairs.bin", "run.h5"]
    assert all(os.path.isabs(p) for p in spec.files())


def test_files_leaves_out_urls_and_refuses_an_unknown_self(tmp_path):
    url = ss.Url("https://example.org/r.npy", "0" * 64, 10)
    spec = ss.RecordingSpec("u", [ss.Table("t", ss.NoIndex(), [ss.Column("r", "double")],
                                           [ss.Part({"r": ss.Npy(url)})])])
    assert spec.files() == [] and spec.urls() == [url]
    selfish = ss.RecordingSpec("s", [ss.Table("t", ss.NoIndex(), [ss.Column("r", "double")],
                                              [ss.Part({"r": ss.Hdf5(ss.SELF, "/r")})])])
    with pytest.raises(ss.SpecError, match="file holding the spec"):
        selfish.files()


def test_files_names_a_writers_own_file_once_loaded(tmp_path):
    path = tmp_path / "w.h5"
    with ss.RecordingWriter(path, id="w") as writer:
        writer.table("w", time=ss.RegularTime(step="1 ms"), columns=[ss.Column("x", "double")])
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
    assert moved.identity() == spec.identity()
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
    bundled = ss.bundle(spec, out, "mixed")
    assert sorted(os.listdir(out)) == ["mixed.ssrec", "pairs.bin", "ramp.npy", "run.h5", "trial.csv"]
    csv = spec.tables[0].parts[0].arrays["a"]
    assert os.path.getsize(out / "trial.csv") == csv.byte_range[1]
    assert os.path.getsize(out / "pairs.bin") == 69_999 * 10 + 2 + 8  # y's extent reaches furthest
    assert np.load(out / "ramp.npy").shape == (70_000,) and np.load(out / "ramp.npy").dtype == np.dtype(">f4")
    with h5py.File(out / "run.h5") as f:
        assert sorted(f) == ["grid", "names", "rec"]  # only what the spec reads
        assert f["grid"].shape == (66_000, 3) and f["rec"].shape == (66_000,)
    assert bundled.identity() == spec.identity()
    assert bundled.content_sha256() == spec.content_sha256()
    assert all(os.path.dirname(p) == str(out) for p in bundled.files())
    loaded = ss.load(out / "mixed.ssrec", confine=True)
    assert loaded == bundled
    saved = json.loads((out / "mixed.ssrec").read_text())
    assert saved["tables"][0]["parts"][0]["arrays"]["a"]["file"] == {"kind": "path", "path": "trial.csv"}
    before, after = _values(spec), _values(loaded)
    assert before.keys() == after.keys()
    for key in before:
        np.testing.assert_array_equal(before[key], after[key])


def test_bundle_refuses_an_unchecked_spec(tmp_path):
    spec = ss.from_csv(_csv(tmp_path / "t.csv"), step="1 s")
    with pytest.raises(ss.SpecError, match="spec.checked"):
        ss.bundle(spec, tmp_path / "out", "t")
    assert not (tmp_path / "out").exists()


def test_a_changed_source_raises_and_leaves_nothing(tmp_path):
    spec = _mixed(tmp_path / "src")
    ramp = np.load(tmp_path / "src" / "ramp.npy")
    ramp[139_999] = -1  # past the extent: not copied, so no matter
    np.save(tmp_path / "src" / "ramp.npy", ramp)
    ss.bundle(spec, tmp_path / "fine", "mixed")
    ramp[66_000] = -1  # in block 1
    np.save(tmp_path / "src" / "ramp.npy", ramp)
    out = tmp_path / "out"
    with pytest.raises(ss.SourceChangedError, match="ramp.npy.*nothing was bundled") as caught:
        ss.bundle(spec, out, "mixed")
    assert caught.value.block == 1
    assert os.listdir(out) == []


def test_two_sources_of_one_name_get_distinct_names(tmp_path):
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        np.save(tmp_path / sub / "x.npy", np.arange(5.0) + (sub == "b"))
    spec = ss.RecordingSpec("two", [ss.Table("t", ss.NoIndex(), [ss.Column("p", "double"), ss.Column("q", "double")],
                                             [ss.Part({"p": ss.Npy(tmp_path / "a" / "x.npy"),
                                                       "q": ss.Npy(tmp_path / "b" / "x.npy")})])]).checked()
    bundled = ss.bundle(spec, tmp_path / "out", "two")
    assert [os.path.basename(p) for p in bundled.files()] == ["x.npy", "x-2.npy"]
    np.testing.assert_array_equal(np.load(tmp_path / "out" / "x-2.npy"), np.arange(5.0) + 1)


def test_bundle_overwrites_nothing(tmp_path):
    spec = ss.from_npy(_save(tmp_path / "r.npy"), step="1 s").checked()
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "r.npy").write_bytes(b"mine")
    with pytest.raises(ss.Error, match="already there"):
        ss.bundle(spec, tmp_path / "out", "r")
    assert (tmp_path / "out" / "r.npy").read_bytes() == b"mine"
    assert os.listdir(tmp_path / "out") == ["r.npy"]


def test_bundle_refuses_a_stem_with_folders(tmp_path):
    spec = ss.from_npy(_save(tmp_path / "r.npy"), step="1 s").checked()
    with pytest.raises(ss.SpecError, match="stem"):
        ss.bundle(spec, tmp_path / "out", "a/b")


def test_bundle_copies_a_downloaded_url_and_refuses_one_not_downloaded(tmp_path):
    local = _save(tmp_path / "r.npy")
    data = local.read_bytes()
    url = ss.Url("https://data.example.org/runs/r%20one.npy", hashlib.sha256(data).hexdigest(), len(data))
    checked_local = ss.Npy(local).checked()
    spec = ss.RecordingSpec("u", [ss.Table("t", ss.NoIndex(), [ss.Column("r", "double")],
                                           [ss.Part({"r": ss.Npy(url, rows=checked_local.rows,
                                                                 check=checked_local.check)})])])
    with pytest.raises(ss.NotDownloaded):
        ss.bundle(spec, tmp_path / "out", "u")
    assert not (tmp_path / "out").exists()
    folder = ss.download_folder()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / url.sha256).write_bytes(data)
    assert url.downloaded()
    bundled = ss.bundle(spec, tmp_path / "out", "u")
    assert [os.path.basename(p) for p in bundled.files()] == ["r one.npy"]
    assert bundled.content_sha256() == spec.content_sha256()
    np.testing.assert_array_equal(np.load(tmp_path / "out" / "r one.npy"), np.arange(10.0))


def test_bundle_of_a_writers_own_file(tmp_path):
    path = tmp_path / "w.h5"
    with ss.RecordingWriter(path, id="w") as writer:
        writer.table("w", time=ss.RegularTime(step="1 ms"), columns=[ss.Column("x", "double")])
        writer.write("w", {"x": np.arange(5.0)})
    spec = ss.load(path)
    bundled = ss.bundle(spec, tmp_path / "out", "w")
    assert sorted(os.listdir(tmp_path / "out")) == ["w.h5", "w.ssrec"]
    assert bundled.identity() == spec.identity()
    np.testing.assert_array_equal(_values(ss.load(tmp_path / "out" / "w.ssrec"))[("w", 0, "x")], np.arange(5.0))


# --------------------------------------------------------------- index_values


def _index_values(index, parts, columns=(("v", "double"),)):
    """index_values of every part of a one-table spec."""
    table = ss.Table("t", index, [ss.Column(n, d) for n, d in columns], parts)
    with ss.RecordingSpec("i", [table]).open() as recording:
        return [part.index_values() for part in recording.table("t").parts()], recording


def test_index_values_of_regular_indexes(tmp_path):
    a, b = _npys(tmp_path, 4, 3)
    (first, second), _ = _index_values(ss.NoIndex(), [ss.Part({"v": ss.Npy(a)}), ss.Part({"v": ss.Npy(b)})])
    assert first.dtype == np.int64 and first.tolist() == [0, 1, 2, 3] and second.tolist() == [4, 5, 6]
    (ints,), _ = _index_values(ss.RegularInt(start=-5, step=3), [ss.Part({"v": ss.Npy(a)})])
    assert ints.dtype == np.int64 and ints.tolist() == [-5, -2, 1, 4]
    (floats,), _ = _index_values(ss.RegularFloat(start="0.1", step="1/3"), [ss.Part({"v": ss.Npy(a)})])
    assert floats.tolist() == [float(Fraction(1, 10) + n * Fraction(1, 3)) for n in range(4)]
    (moments,), _ = _index_values(ss.RegularTime(start="2026-12-18T09:00:00Z", step="1/3 s"),
                                  [ss.Part({"v": ss.Npy(a)})])
    assert moments.dtype == np.dtype("datetime64[ns]")
    assert moments.tolist() == np.array(["2026-12-18T09:00:00", "2026-12-18T09:00:00.333333333",
                                         "2026-12-18T09:00:00.666666667", "2026-12-18T09:00:01"],
                                        dtype="datetime64[ns]").tolist()
    (elapsed,), _ = _index_values(ss.RegularTime(start="-2 ms", step="250 us"), [ss.Part({"v": ss.Npy(a)})])
    assert elapsed.dtype == np.dtype("timedelta64[ns]")
    assert elapsed.astype(np.int64).tolist() == [-2_000_000, -1_750_000, -1_500_000, -1_250_000]


def test_index_values_of_a_part_by_start_row_and_a_range(tmp_path):
    a, b = _npys(tmp_path, 4, 5)
    parts = [ss.Part({"v": ss.Npy(a)}), ss.Part({"v": ss.Npy(b)}, start_row=10)]
    table = ss.Table("t", ss.RegularTime(start="2026-01-01T00:00:00Z", step="1 s"), [ss.Column("v", "double")], parts)
    with ss.RecordingSpec("i", [table]).open() as recording:
        second = list(recording.table("t").parts())[1]
        values = second.index_values(1, 3)
        assert values.tolist() == np.array(["2026-01-01T00:00:11", "2026-01-01T00:00:12"],
                                           dtype="datetime64[ns]").tolist()
        assert second.index_values(5).size == 0
        with pytest.raises(IndexError):
            second.index_values(2, 6)
        with pytest.raises(IndexError):
            second.index_values(3, 2)


@pytest.mark.parametrize(("start", "step"), [("2019-12-30", "3 day"), ("2020-W51", "1 week"), ("2015-W52", "2 week"),
                                             ("1999-11", "5 month"), ("2023-Q3", "1 quarter"), ("0998", "1 year")])
def test_index_values_of_a_calendar_are_its_periods(tmp_path, start, step):
    (path,) = _npys(tmp_path, 120)
    (values,), _ = _index_values(ss.RegularCalendar(start=start, step=step), [ss.Part({"v": ss.Npy(path)})])
    first = parse_period(start, "start")
    count = int(step.split()[0])
    assert values.dtype == object
    assert values.tolist() == [str(Period(first.kind, first.ordinal + row * count)) for row in range(120)]


def test_index_values_of_an_irregular_index_are_its_column(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("time,v\n2026-01-01T00:00:00Z,1\n2026-01-01T00:00:01.5Z,2\n")
    spec = ss.from_csv(path, time="time")
    with spec.open() as recording:
        (part,) = recording.table(spec.tables[0].name).parts()
        values = part.index_values()
        assert values.dtype == np.dtype("datetime64[ns]")
        assert values.tolist() == np.array(["2026-01-01T00:00:00", "2026-01-01T00:00:01.5"],
                                           dtype="datetime64[ns]").tolist()
    path.write_text("t,v\n0,1\n2.5,2\n")
    spec = ss.from_csv(path, time="t", unit="ms")
    with spec.open() as recording:
        (part,) = recording.table(spec.tables[0].name).parts()
        assert part.index_values().tolist() == [0.0, 2.5]


def test_index_values_of_a_moment_beyond_datetime64_raises(tmp_path):
    (path,) = _npys(tmp_path, 3)
    with pytest.raises(ss.Error, match="1678 to 2262"):
        _index_values(ss.RegularTime(start="2262-04-11T23:47:16Z", step="1 s"), [ss.Part({"v": ss.Npy(path)})])


# --------------------------------------------------------------- error.array


def test_every_error_carries_its_array(tmp_path):
    assert ss.Error("x").array is None and ss.SpecError("x").array is None
    (path,) = _npys(tmp_path, 70_000)
    spec = ss.from_npy(path, step="1 s").checked()
    array = spec.tables[0].parts[0].arrays["p0"]
    os.unlink(path)
    with spec.open() as recording:
        (part,) = recording.table(spec.tables[0].name).parts()
        with pytest.raises(ss.SourceMissingError) as caught:
            part.arrays["p0"]
        assert caught.value.array == array
    np.save(path, np.arange(70_000, dtype=np.float64) + (np.arange(70_000) == 69_000))
    with spec.open() as recording:
        (part,) = recording.table(spec.tables[0].name).parts()
        source = part.arrays["p0"]
        assert source.array == array
        source.read_range(0, 10)
        with pytest.raises(ss.SourceChangedError) as caught:
            source.read_range(68_000, 70_000)
        assert caught.value.array == array and caught.value.block == 1


def test_a_check_of_values_carries_its_array(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("v,s\n1,0\n2,7\n")
    spec = ss.from_csv(path, step="1 s", status={"v": "s"}, codes=ss.VALID_INVALID)
    with spec.open() as recording:
        (part,) = recording.table(spec.tables[0].name).parts()
        with pytest.raises(ss.SourceChangedError, match="not declared") as caught:
            part.status["v"].read_range(0, 2)
        assert caught.value.array == spec.tables[0].parts[0].status["v"]


# --------------------------------------------------------------- array_identity


def test_array_identity_is_the_identity_level_2_reads(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("v,c,s\n1,2,0\n2,3,1\n")
    spec = ss.from_csv(path, step="1 s", types={"c": "category"}, categories={"c": {2: "two", 3: "three"}},
                       status={"v": "s"}, codes=ss.VALID_INVALID).checked()
    table = spec.tables[0]
    parts = spec.identity_json()["tables"][0]["parts"][0]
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


# --------------------------------------------------------------- index constructors


def test_time_indexes_take_datetimes_and_timedeltas():
    moment = dt.datetime(2026, 12, 18, 10, 0, 0, 250_000, tzinfo=dt.timezone(dt.timedelta(hours=1)))
    index = ss.RegularTime(start=moment, step=dt.timedelta(milliseconds=1))
    assert index.to_json() == {"kind": "regularTime", "start": "2026-12-18T09:00:00.25Z", "step": "1 ms"}
    assert ss.RegularTime(start=np.datetime64("2026-12-18T09:00:00.000000001"),
                          step=np.timedelta64(90, "s")).to_json() == {
        "kind": "regularTime", "start": "2026-12-18T09:00:00.000000001Z", "step": "90 s"}
    assert ss.RegularTime(start=np.datetime64("2026-12"), step=np.timedelta64(2, "h")).start == "2026-12-01T00:00:00Z"
    assert ss.RegularTime(start=dt.timedelta(seconds=-3), step=np.timedelta64(250, "us")).to_json() == {
        "kind": "regularTime", "start": "-3 s", "step": "250 us"}
    assert ss.RegularTime(start=dt.timedelta(0), step=np.timedelta64(1, "ps")).step == "1/1000000000000 s"
    assert ss.IrregularTime(column="t", unit="ms", start=dt.datetime(2026, 1, 1, tzinfo=UTC),
                            gap_over=dt.timedelta(minutes=2)).to_json() == {
        "kind": "irregularTime", "column": "t", "unit": "ms", "start": "2026-01-01T00:00:00Z", "gapOver": "2 min"}


def test_a_naive_datetime_and_a_bare_number_are_refused():
    with pytest.raises(ss.SpecError, match="give it a tz"):
        ss.RegularTime(start=dt.datetime(2026, 1, 1), step="1 s")
    with pytest.raises(ss.SpecError, match="bare number"):
        ss.RegularTime(step=0.001)
    with pytest.raises(ss.SpecError, match="fixed length"):
        ss.RegularTime(step=np.timedelta64(1, "M"))
    with pytest.raises(ss.SpecError, match="NaT"):
        ss.RegularTime(start=np.datetime64("NaT"), step="1 s")
    with pytest.raises(ss.SpecError, match="nanoseconds"):
        ss.RegularTime(start=np.datetime64("2026-01-01T00:00:00.000000000001"), step="1 s")


def test_calendars_take_dates():
    assert ss.RegularCalendar(start=dt.date(2024, 4, 1), step="1 quarter").start == "2024-Q2"
    assert ss.RegularCalendar(start=dt.date(2024, 1, 15), step="1 day").start == "2024-01-15"
    assert ss.RegularCalendar(start=dt.date(2024, 12, 30), step="1 week").start == "2025-W01"
    assert ss.RegularCalendar(start=np.datetime64("2024-03-01"), step="2 month").start == "2024-03"
    assert ss.RegularCalendar(start=dt.date(2024, 1, 1), step="1 year").start == "2024"
    with pytest.raises(ss.SpecError, match="not the first day of a month"):
        ss.RegularCalendar(start=dt.date(2024, 1, 2), step="1 month")
    with pytest.raises(ss.SpecError, match="not a datetime"):
        ss.RegularCalendar(start=dt.datetime(2024, 1, 1, tzinfo=UTC), step="1 day")


@pytest.mark.parametrize(("value", "text"), [
    (0.1, "0.1"), (1e-05, "0.00001"), (1e20, "100000000000000000000"), (2.5, "2.5"), (-0.0, "0"), (3, "3"),
    (np.float32(0.1), "0.1"), (Fraction(1, 8), "0.125"), (Fraction(1, 3), "1/3"), (Fraction(-7, 2), "-3.5"),
    (decimal.Decimal("1.50"), "1.5"), (np.int64(4), "4"), (5e-324, None)])
def test_regular_float_takes_numbers_exactly(value, text):
    index = ss.RegularFloat(start=value, step=value if value > 0 else 1)
    if text is not None:
        assert index.start == text
    if isinstance(value, float):
        assert float(index.start) == value


def test_regular_float_refuses_what_is_not_finite():
    with pytest.raises(ss.SpecError, match="finite"):
        ss.RegularFloat(step=float("nan"))
    with pytest.raises(ss.SpecError, match="finite"):
        ss.RegularFloat(step=float("inf"))


def test_regular_int_keeps_plain_ints():
    index = ss.RegularInt(start=np.int64(3), step=np.int32(2))
    assert type(index.start) is int and type(index.step) is int
    assert json.dumps(index.to_json())


def test_a_parts_start_takes_the_same_values(tmp_path):
    a, b = _npys(tmp_path, 3, 3)
    time = ss.Table("t", ss.RegularTime(start=dt.datetime(2026, 1, 1, tzinfo=UTC), step=dt.timedelta(seconds=1)),
                    [ss.Column("v", "double")],
                    [ss.Part({"v": ss.Npy(a)}),
                     ss.Part({"v": ss.Npy(b)}, start=np.datetime64("2026-01-01T00:01:00"))])
    assert time.parts[1].start == "2026-01-01T00:01:00Z"
    assert time.to_json()["parts"][1]["start"] == "2026-01-01T00:01:00Z"
    calendar = ss.Table("c", ss.RegularCalendar(start="2024-01", step="1 month"), [ss.Column("v", "double")],
                        [ss.Part({"v": ss.Npy(a)}), ss.Part({"v": ss.Npy(b)}, start=dt.date(2024, 6, 1))])
    assert calendar.parts[1].start == "2024-06"
    number = ss.Table("n", ss.RegularFloat(step=0.5), [ss.Column("v", "double")],
                      [ss.Part({"v": ss.Npy(a)}), ss.Part({"v": ss.Npy(b)}, start=10.25)])
    assert number.parts[1].start == "10.25"
    with pytest.raises(ss.SpecError, match="give it a tz"):
        ss.Table("t", ss.RegularTime(step="1 s"), [ss.Column("v", "double")],
                 [ss.Part({"v": ss.Npy(a)}, start=dt.datetime(2026, 1, 1))])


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
