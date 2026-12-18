"""CSV columns (doc/seriessource.md, sections 5.2 to 5.4, 6.1 and 6.4)."""

import csv
import dataclasses
import io
import os
import random
import shutil

import numpy as np
import pytest

import seriessource as ss

B = ss.BLOCK_ROWS


def _write(path, text, encoding="utf-8"):
    path.write_bytes(text.encode(encoding))
    return path


def _read(spec, dtype=None, **kwargs):
    with spec.open(dtype, **kwargs) as array:
        if dtype is None or dtype in ("text", "category", "calendarPeriod"):
            return list(array.read_strings(0, array.length))
        return array.read_range(0, array.length)


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    """A 200,000-row CSV of three numeric columns."""
    path = tmp_path_factory.mktemp("csv") / "big.csv"
    rng = np.random.default_rng(1)
    n = 200_000
    t = np.arange(n) / 1000
    x = rng.normal(size=n)
    k = rng.integers(-1000, 1000, size=n)
    with open(path, "w") as handle:
        handle.write("Time (s),x,count\n")
        for row in zip(t, x, k):
            handle.write(f"{float(row[0])!r},{float(row[1])!r},{int(row[2])}\n")
    return path


# --- against numpy reading each column alone --------------------------------


def test_each_column_matches_numpy(big):
    expected = np.loadtxt(big, delimiter=",", skiprows=1)
    for number, name in enumerate(["Time (s)", "x"]):
        np.testing.assert_array_equal(_read(ss.CsvColumn(big, name), "double"), expected[:, number])
    np.testing.assert_array_equal(_read(ss.CsvColumn(big, "count"), "integer"), expected[:, 2].astype(np.int64))


def test_checked_reads_match_and_seek_by_block(big):
    expected = np.loadtxt(big, delimiter=",", skiprows=1, usecols=1)
    spec = ss.CsvColumn(big, "x").checked()
    assert spec.check.first_block == 0 and len(spec.check.blocks) == 4
    assert spec.byte_range == (len("Time (s),x,count\n"), os.path.getsize(big))
    with spec.open("double") as array:
        assert array.length == 200_000
        np.testing.assert_array_equal(array.read_range(B, 2 * B + 3), expected[B:2 * B + 3])
        np.testing.assert_array_equal(array.read_range(199_990, 200_000), expected[-10:])
        assert sorted(array._core._kept) == [1, 2, 3]  # block 0 was not needed


def test_a_range_of_records(big):
    whole = ss.CsvColumn(big, "x").checked()
    starts = [whole.check.first_start] + [b.end for b in whole.check.blocks]
    # From the start of block 1 to two records into block 3.
    with open(big, "rb") as handle:
        handle.seek(starts[3])
        two = len(handle.readline()) + len(handle.readline())
    part = ss.CsvColumn(big, "x", byte_range=(starts[1], starts[3] + two)).checked()
    assert part.check.first_block == 1
    assert part.check.blocks[0] == whole.check.blocks[1]  # the file's blocks
    assert part.check.blocks[-1].rows == 2
    expected = np.loadtxt(big, delimiter=",", skiprows=1, usecols=1)
    np.testing.assert_array_equal(_read(part, "double"), expected[B:3 * B + 2])
    assert ss.array_from_json(part.to_json()) == part


def test_a_range_starting_inside_a_block(big):
    with open(big, "rb") as handle:
        handle.readline()
        for _ in range(10):
            handle.readline()
        start = handle.tell()
        handle.readline()
        end = handle.tell()
    expected = np.loadtxt(big, delimiter=",", skiprows=1, usecols=1)
    for spec in (ss.CsvColumn(big, "x", byte_range=(start, end)),
                 ss.CsvColumn(big, "x", byte_range=(start, end)).checked()):
        np.testing.assert_array_equal(_read(spec, "double"), expected[10:11])
    with pytest.raises(ss.SourceChangedError, match="not the start of a record"):
        ss.CsvColumn(big, "x", byte_range=(start + 1, end)).open()
    with pytest.raises(ss.SourceChangedError, match="inside a record"):
        ss.CsvColumn(big, "x", byte_range=(start, end - 2)).open()
    with pytest.raises(ss.SourceChangedError, match="inside .* header"):
        ss.CsvColumn(big, "x", byte_range=(3, end)).open()


# --- what the format allows -------------------------------------------------


def test_quotes_line_ends_and_escapes(tmp_path):
    path = _write(tmp_path / "q.csv", 'name,note\r\n"Smith, J","said ""hi""\r\nthen left"\r\nplain,\r\n"",x\r\n')
    assert _read(ss.CsvColumn(path, "name")) == ["Smith, J", "plain", ""]
    assert _read(ss.CsvColumn(path, "note")) == ['said "hi"\r\nthen left', None, "x"]
    spec = ss.CsvColumn(path, "note").checked()
    assert _read(spec) == ['said "hi"\r\nthen left', None, "x"]


def test_bom_decimal_comma_units_row_and_skipped_lines(tmp_path):
    path = _write(tmp_path / "eu.csv", "\ufeff# rig 2\n# 18 Dec\nZeit;Kraft\ns;N\n0,5;1,25\n1,0;-2e3\n")
    fmt = ss.CsvFormat(delimiter=";", decimal=",", skip_lines=2, skip_after_header=1)
    np.testing.assert_array_equal(_read(ss.CsvColumn(path, "Kraft", format=fmt), "double"), [1.25, -2000.0])
    np.testing.assert_array_equal(_read(ss.CsvColumn(path, "Zeit", format=fmt), "double"), [0.5, 1.0])


def test_last_record_without_its_line_end(tmp_path):
    path = _write(tmp_path / "a.csv", "x\n1\n2")
    np.testing.assert_array_equal(_read(ss.CsvColumn(path, "x"), "double"), [1, 2])
    spec = ss.CsvColumn(path, "x").checked()
    np.testing.assert_array_equal(_read(spec, "double"), [1, 2])
    assert spec.byte_range[1] == os.path.getsize(path)


def test_no_header(tmp_path):
    path = _write(tmp_path / "a.csv", "1,a\n2,b\n")
    fmt = ss.CsvFormat(header=False)
    np.testing.assert_array_equal(_read(ss.CsvColumn(path, column_number=0, format=fmt), "integer"), [1, 2])
    assert _read(ss.CsvColumn(path, column_number=1, format=fmt).checked()) == ["a", "b"]
    with pytest.raises(ss.SpecError):
        ss.CsvColumn(path, "x", format=fmt)
    with pytest.raises(ss.SpecError):
        ss.CsvColumn(path, column_number=0)
    with pytest.raises(ss.SourceChangedError, match="no column 5"):
        _read(ss.CsvColumn(path, column_number=5, format=fmt))


def test_latin1(tmp_path):
    path = _write(tmp_path / "a.csv", "name\nCafé\n", encoding="latin-1")
    assert _read(ss.CsvColumn(path, "name", format=ss.CsvFormat(encoding="latin-1"))) == ["Café"]
    with pytest.raises(ss.SourceChangedError, match="not utf-8"):
        _read(ss.CsvColumn(path, "name"))
    with pytest.raises(ss.SpecError, match="keep ASCII"):
        ss.CsvFormat(encoding="utf-16")


def test_missing_text(tmp_path):
    path = _write(tmp_path / "a.csv", "x,y\nNA,1\n,2\n\"NA\",3\n")
    fmt = ss.CsvFormat(missing="NA")
    assert _read(ss.CsvColumn(path, "x", format=fmt)) == [None, None, "NA"]  # quoted is text
    with pytest.raises(ss.SourceChangedError, match="line 4.*'NA' is not a number"):
        _read(ss.CsvColumn(path, "x", format=fmt), "double")  # quoted, "NA" is text


# --- types ------------------------------------------------------------------


def _column(tmp_path, cells, name="c.csv"):
    # A second column, so an empty cell is not an empty line.
    return ss.CsvColumn(_write(tmp_path / name, "v,k\n" + "".join(f"{c},0\n" for c in cells)), "v")


def test_double(tmp_path):
    spec = _column(tmp_path, ["0.1", "-1e-300", "1.", ".5", "+3", "inf", "-INF", "NaN", ""])
    values = _read(spec, "double")
    assert values.dtype == np.float64
    np.testing.assert_array_equal(values[:7], [0.1, -1e-300, 1.0, 0.5, 3.0, np.inf, -np.inf])
    assert np.isnan(values[7:]).all()
    for bad in ["1_000", " 1", "0x10", "1e", "infinity", '"1,5"', "１２", "\u0661"]:
        with pytest.raises(ss.SourceChangedError, match="line 3, column 'v'.*not a number"):
            _read(_column(tmp_path, ["1", bad], name="bad.csv"), "double")


def test_integers(tmp_path):
    spec = _column(tmp_path, ["0", "-5", "+7", "9007199254740993"])
    np.testing.assert_array_equal(_read(spec, "integer"), [0, -5, 7, 9007199254740993])
    with pytest.raises(ss.SourceChangedError, match="from 0"):
        _read(spec, "natural")
    with pytest.raises(ss.SourceChangedError, match="beyond 2\\^53"):
        _read(spec, "integer", nullable=True)
    gaps = _column(tmp_path, ["1", "", "3"], name="gaps.csv")
    with pytest.raises(ss.SourceChangedError, match="line 3.*no value"):
        _read(gaps, "integer")
    values = _read(gaps, "integer", nullable=True)
    assert values.dtype == np.float64 and np.isnan(values[1]) and values[2] == 3
    with pytest.raises(ss.SourceChangedError, match="whole number"):
        _read(_column(tmp_path, ["1.0"], name="f.csv"), "integer")
    with pytest.raises(ss.SourceChangedError, match="64 bits"):
        _read(_column(tmp_path, [str(2**63)], name="big.csv"), "integer")


def test_boolean(tmp_path):
    np.testing.assert_array_equal(_read(_column(tmp_path, ["true", "FALSE", "True"]), "boolean"), [1, 0, 1])
    with pytest.raises(ss.SourceChangedError, match="true or false"):
        _read(_column(tmp_path, ["1"], name="b.csv"), "boolean")


def test_dates_and_times(tmp_path):
    dates = _read(_column(tmp_path, ["2024-02-29", "1970-01-01"]), "date")
    np.testing.assert_array_equal(dates, np.array(["2024-02-29", "1970-01-01"], dtype="datetime64[D]"))
    with pytest.raises(ss.SourceChangedError, match="exists"):
        _read(_column(tmp_path, ["2023-02-29"], name="d.csv"), "date")
    times = _read(_column(tmp_path, ["2026-12-18T09:00:00Z", "2026-12-18T10:00:00.123456789+01:00",
                                     "2026-12-18 08:59Z", "2026-12-18T09:00:00-0130"], name="t.csv"), "datetime")
    expected = np.array(["2026-12-18T09:00:00", "2026-12-18T09:00:00.123456789", "2026-12-18T08:59:00",
                         "2026-12-18T10:30:00"], dtype="datetime64[ns]")
    np.testing.assert_array_equal(times, expected)
    for bad, why in [("2026-12-18T09:00:00", "with Z or an offset"), ("2026-12-18T24:00:00Z", "exists"),
                     ("1500-01-01T00:00:00Z", "1678 to 2261")]:
        with pytest.raises(ss.SourceChangedError, match=why):
            _read(_column(tmp_path, [bad], name="bad.csv"), "datetime")
    nat = _read(_column(tmp_path, [""], name="nat.csv"), "datetime", nullable=True)
    assert np.isnat(nat[0])


def test_calendar_periods_and_text(tmp_path):
    spec = _column(tmp_path, ["2024-01-15", "2024-W03", "2024-01", "2024-Q1", "2024"])
    assert _read(spec, "calendarPeriod") == ["2024-01-15", "2024-W03", "2024-01", "2024-Q1", "2024"]
    with pytest.raises(ss.SourceChangedError, match="calendar period"):
        _read(_column(tmp_path, ["2024/01"], name="p.csv"), "calendarPeriod")
    with pytest.raises(ss.SpecError, match="dtype"):
        spec.open("float")


# --- records that do not fit -------------------------------------------------


@pytest.mark.parametrize("text, match", [
    ("x,y\n1,2\n3\n", "line 3: the record has 1 cells, not the 2"),
    ("x,y\n1,2\n3,4,5\n", "line 3: the record has 3"),
    ("x,y\n1,2\n\n", "line 3: the record has 1"),
    ('x,y\n1,"2\n', "line 2: a quote is not closed"),
    ('x,y\n1,"2"3\n', "text after a closing quote"),
    ('x,y\n1,2"3"\n', "quote inside an unquoted cell"),
])
def test_records_that_do_not_fit_raise_with_their_line(tmp_path, text, match):
    path = _write(tmp_path / "a.csv", text)
    with pytest.raises(ss.SourceChangedError, match=match):
        _read(ss.CsvColumn(path, "x"))


def test_header_problems(tmp_path):
    path = _write(tmp_path / "a.csv", "x,x,y\n1,2,3\n")
    with pytest.raises(ss.SourceChangedError, match="2 times"):
        ss.CsvColumn(path, "x").open()
    assert _read(ss.CsvColumn(path, "y")) == ["3"]
    with pytest.raises(ss.SourceChangedError, match="no column 'z'"):
        ss.CsvColumn(path, "z").open()
    with pytest.raises(ss.SourceChangedError, match="no line end"):
        ss.CsvColumn(_write(tmp_path / "b.csv", "x,y"), "x").open()


# --- checks and change -------------------------------------------------------


def test_a_changed_byte_raises(big, tmp_path):
    path = tmp_path / "big.csv"
    shutil.copy(big, path)
    spec = ss.CsvColumn(path, "x").checked()
    data = bytearray(path.read_bytes())
    at = data.index(b"\n", 3_000_000) + 1
    data[at] = ord("9") if data[at] != ord("9") else ord("8")
    path.write_bytes(data)
    with spec.open("double") as array:
        array.read_range(0, 10)  # block 0 is not where the change is
        with pytest.raises(ss.SourceChangedError, match="not what its check says"):
            array.read_range(0, array.length)


def test_a_changed_header_raises_at_open(tmp_path):
    path = _write(tmp_path / "a.csv", "x,y\n1,2\n")
    spec = ss.CsvColumn(path, "x").checked()
    _write(path, "x,z\n1,2\n")
    with pytest.raises(ss.SourceChangedError, match="header"):
        spec.open()


def test_growth_with_and_without_an_extent(tmp_path):
    path = _write(tmp_path / "log.csv", "x\n1\n2\n")
    checked = ss.CsvColumn(path, "x").checked()
    loose = ss.CsvColumn(path, "x")
    with checked.open("double") as fixed, loose.open("double") as whole:
        with open(path, "a") as handle:
            handle.write("3\n")
        os.utime(path, ns=(1, 1))
        np.testing.assert_array_equal(fixed.read_range(0, 2), [1, 2])
        with pytest.raises(ss.SourceChangedError, match="changed after"):
            whole.read_range(0, 2)
    assert ss.CsvColumn(path, "x").checked().check.blocks[0].rows == 3


def test_identity(big, tmp_path):
    spec = ss.CsvColumn(big, "x").checked()
    copy = tmp_path / "copy.csv"
    shutil.copy(big, copy)
    moved = ss.CsvColumn(copy, "x").checked()
    assert moved.identity() == spec.identity()
    with spec.open() as text, spec.open("double") as numbers:
        assert text.identity() != numbers.identity()
    assert ss.CsvColumn(big, "x", format=ss.CsvFormat(delimiter=",")).checked().identity() == spec.identity()


def test_json_round_trip_and_strictness(big):
    spec = ss.CsvColumn(big, "x", format=ss.CsvFormat(delimiter=",", skip_lines=0)).checked()
    obj = spec.to_json()
    assert obj["kind"] == "csv" and obj["format"] == {"delimiter": ",", "skipLines": 0}
    assert set(obj["check"]) == {"kind", "firstBlock", "firstStart", "header", "blocks"}
    assert ss.array_from_json(obj) == spec
    with pytest.raises(ss.SpecError):
        ss.array_from_json({**obj, "rows": [0, 1]})
    with pytest.raises(ss.SpecError):
        ss.array_from_json({**obj, "format": {"delimiter": ",", "quoting": "all"}})
    with pytest.raises(ss.SpecError, match="end where the extent ends"):
        ss.CsvColumn(big, "x", byte_range=(spec.byte_range[0], spec.byte_range[1] - 1), check=spec.check)


# --- random text, against Python's csv module --------------------------------


def test_random_quoted_text_matches_the_csv_module(tmp_path):
    rng = random.Random(7)
    alphabet = ['a', 'b', ',', '"', '\n', '\r\n', ' ', 'é', '1']
    rows = [[("".join(rng.choice(alphabet) for _ in range(rng.randrange(6))) or "z") for _ in range(3)]
            for _ in range(3000)]
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["a", "b", "c"])
    writer.writerows(rows)
    path = _write(tmp_path / "r.csv", buffer.getvalue())
    for number, name in enumerate("abc"):
        got = _read(ss.CsvColumn(path, name).checked())
        assert got == [row[number] for row in rows]


def test_many_columns_one_block_size_reads(tmp_path, monkeypatch):
    """Scanning in small chunks finds the same records as in one."""
    import seriessource.csvarrays as module
    rng = random.Random(3)
    rows = [[f'"{rng.random()}\n"', str(i)] for i in range(5000)]
    path = _write(tmp_path / "s.csv", "a,b\n" + "".join(f"{a},{b}\n" for a, b in rows))
    whole = ss.CsvColumn(path, "b").checked()
    monkeypatch.setattr(module, "_SCAN_BYTES", 7)
    assert ss.CsvColumn(path, "b").checked() == whole
    np.testing.assert_array_equal(_read(whole, "integer"), np.arange(5000))


# --- found in the step-2 review ----------------------------------------------


def test_append_after_a_record_without_its_line_end_raises(tmp_path):
    path = _write(tmp_path / "a.csv", "a\n1\n2")
    checked = ss.CsvColumn(path, "a").checked()
    ranged = ss.CsvColumn(path, "a", byte_range=checked.byte_range)
    with checked.open("double") as reader:
        with open(path, "a") as handle:
            handle.write("5\n3\n")  # the "2" was half of "25"
        os.utime(path, ns=(1, 1))
        with pytest.raises(ss.SourceChangedError, match="half-written"):
            reader.read_range(0, 2)
    for spec in (checked, ranged):  # unchecked, the scan finds the range ends inside a record
        with pytest.raises(ss.SourceChangedError, match="half-written|inside a record"):
            spec.open()
    np.testing.assert_array_equal(_read(ss.CsvColumn(path, "a"), "double"), [1, 25, 3])


def test_an_append_after_a_line_end_is_fine(tmp_path):
    path = _write(tmp_path / "a.csv", "a\n1\n2\n")
    checked = ss.CsvColumn(path, "a").checked()
    with open(path, "a") as handle:
        handle.write("3")
    np.testing.assert_array_equal(_read(checked, "double"), [1, 2])


@pytest.mark.parametrize("dtype, cell", [("integer", "１２"), ("date", "２０２４-01-01"),
                                         ("datetime", "2024-01-15T09:30:00.\u0661Z"),
                                         ("datetime", "2024-01-15T09:30:00+\u0660\u0661:00"),
                                         ("calendarPeriod", "２０２４")])
def test_only_ascii_digits(tmp_path, dtype, cell):
    with pytest.raises(ss.SourceChangedError, match="is not"):
        _read(_column(tmp_path, [cell]), dtype)


@pytest.mark.parametrize("text", ["x\n1\n2\n\n", "x\n1\n\n2\n", "x\r\n1\r\n\r\n", '"x"\n"1"\n\n'])
def test_an_empty_line_raises_with_one_column_too(tmp_path, text):
    with pytest.raises(ss.SourceChangedError, match="empty line"):
        _read(ss.CsvColumn(_write(tmp_path / "a.csv", text), "x"), "double")


def test_one_column_missing_values_use_the_missing_text(tmp_path):
    path = _write(tmp_path / "a.csv", "x\n1\nNA\n2\n")
    np.testing.assert_array_equal(_read(ss.CsvColumn(path, "x", format=ss.CsvFormat(missing="NA")), "double"),
                                  [1, np.nan, 2])


@pytest.mark.parametrize("period", ["2024-13", "2024-00", "2024-W54", "2023-W53", "2024-02-30"])
def test_periods_must_exist(tmp_path, period):
    with pytest.raises(ss.SourceChangedError, match="exists"):
        _read(_column(tmp_path, [period]), "calendarPeriod")
    assert _read(_column(tmp_path, ["2020-W53"], name="ok.csv"), "calendarPeriod") == ["2020-W53"]


def test_header_names_are_literal(tmp_path):
    path = _write(tmp_path / "a.csv", '"x",NA\n1,2\n')
    fmt = ss.CsvFormat(missing="NA")
    assert _read(ss.CsvColumn(path, "NA", format=fmt), "integer").tolist() == [2]


def test_numpy_integers_in_a_check(tmp_path):
    path = _write(tmp_path / "a.csv", "x\n1\n2\n")
    check = ss.CsvColumn(path, "x").checked().check
    block = check.blocks[0]
    numpyish = ss.CsvCheck(np.int64(0), np.int64(check.first_start), check.header,
                           (ss.CsvBlock(np.int64(block.rows), np.int64(block.end), block.sha256),))
    spec = ss.CsvColumn(path, "x", byte_range=(np.int64(2), np.int64(block.end)), check=numpyish)
    assert spec.identity() == ss.CsvColumn(path, "x").checked().identity()
    assert ss.array_from_json(spec.to_json()) == spec


def test_decimal_and_delimiter_must_differ():
    with pytest.raises(ss.SpecError, match="two cells"):
        ss.CsvFormat(decimal=",")


def test_empty_checked_extent_must_be_at_a_record_start(tmp_path):
    path = _write(tmp_path / "a.csv", "x\n10\n20\n")
    check = ss.CsvColumn(path, "x", byte_range=(5, 5)).checked().check
    assert _read(ss.CsvColumn(path, "x", byte_range=(5, 5), check=check), "double").size == 0
    with pytest.raises(ss.SourceChangedError, match="not the start of a record"):
        ss.CsvColumn(path, "x", byte_range=(4, 4), check=check).open()


def test_reading_in_small_pieces_parses_each_block_once(big, monkeypatch):
    import seriessource.csvarrays as module
    calls = []
    original = module._CsvCore._read_block
    monkeypatch.setattr(module._CsvCore, "_read_block", lambda self, *a: (calls.append(a[0]), original(self, *a))[1])
    with ss.CsvColumn(big, "x").open("double") as array:
        for piece in array.iter_blocks(1000):
            pass
    assert sorted(set(calls)) == calls == [0, 1, 2, 3]


def test_reader_identity_ignores_what_does_not_change_values(big):
    spec = ss.CsvColumn(big, "x").checked()
    with spec.open() as a, spec.open("text") as b, spec.open("category") as c:
        assert a.identity() == b.identity() == c.identity()
    with spec.open("double") as a, spec.open("double", nullable=True) as b:
        assert a.identity() == b.identity()
    with spec.open("integer") as a, spec.open("integer", nullable=True) as b:
        assert a.identity() != b.identity()


def test_random_quoted_records_across_blocks_and_ranges(tmp_path, monkeypatch):
    """Quoted cells with line ends, across block boundaries, in ranges, with
    tiny scan chunks, against Python's csv module."""
    import seriessource.csvarrays as module
    rng = random.Random(11)
    alphabet = ["a", ",", '"', "\n", "\r\n", "é", "1"]
    rows = [["".join(rng.choice(alphabet) for _ in range(rng.randrange(1, 5))), str(i)] for i in range(B + 300)]
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\r\n", quoting=csv.QUOTE_ALL)
    writer.writerow(["text", "n"])
    writer.writerows(rows)
    path = _write(tmp_path / "r.csv", buffer.getvalue())
    whole = ss.CsvColumn(path, "text").checked()
    assert _read(whole) == [row[0] for row in rows]
    monkeypatch.setattr(module, "_SCAN_BYTES", 13)
    assert ss.CsvColumn(path, "text").checked() == whole
    data = path.read_bytes()
    offsets, pos = [], whole.byte_range[0]  # each record's start, as the csv module wrote it
    for row in rows:
        offsets.append(pos)
        pos += len(('"' + '","'.join(cell.replace('"', '""') for cell in row) + '"\r\n').encode())
    assert pos == len(data)
    for first, last in [(B - 2, B + 2), (5, 6), (B + 299, B + 300)]:
        end = offsets[last] if last < len(offsets) else len(data)
        part = ss.CsvColumn(path, "n", byte_range=(offsets[first], end))
        assert _read(part, "integer").tolist() == list(range(first, last))
        assert _read(part.checked(), "integer").tolist() == list(range(first, last))


def test_spec_and_reader_identities_agree(tmp_path):
    """Found in the level-2 design review: a checked CSV's spec identity left
    out the type its reader adds."""
    path = _write(tmp_path / "a.csv", "x\n1\n2\n")
    for spec in (ss.CsvColumn(path, "x"), ss.CsvColumn(path, "x").checked()):
        with spec.open() as text, spec.open("double") as numbers:
            assert text.identity() == spec.identity() == spec.identity("text")
            assert numbers.identity() == spec.identity("double") != spec.identity()


def test_url_identity_needs_no_download(isolated_downloads):
    url = ss.Url("https://data.example/a.npy", "0" * 64, 10)
    isolated_downloads.opener = lambda u: (_ for _ in ()).throw(AssertionError("downloaded"))
    assert ss.Npy(url).identity() == ss.Npy(url).identity()


def test_columns_sharing_a_file_read_it_once(tmp_path, monkeypatch):
    """Requirement 4: several columns of one CSV, one pass."""
    import seriessource.csvarrays as module
    path = tmp_path / "w.csv"
    path.write_text("a,b,c\n" + "".join(f"{i},{i * 2},x{i}\n" for i in range(200_000)))
    for checked in (False, True):
        spec = {n: ss.CsvColumn(path, n) for n in "abc"}
        if checked:
            first = spec["a"].checked()
            spec = {n: dataclasses.replace(s, byte_range=first.byte_range, check=first.check) for n, s in spec.items()}
        calls, scans = [], []
        read, find = module._CsvCore._read_block, module._CsvCore._find_records
        monkeypatch.setattr(module._CsvCore, "_read_block", lambda self, *a: (calls.append(a[0]), read(self, *a))[1])
        monkeypatch.setattr(module._CsvCore, "_find_records", lambda self: (scans.append(1), find(self))[1])
        share = module.CsvShare()
        readers = [spec["a"].open("integer", share=share), spec["b"].open("integer", share=share),
                   spec["c"].open(share=share)]
        for reader in readers:
            for _ in reader.iter_blocks(50_000):
                pass
        assert readers[1].read_range(199_999, 200_000).tolist() == [399_998]
        assert sorted(calls) == [0, 1, 2, 3] and len(scans) == (0 if checked else 1)
        for reader in readers:
            reader.close()
        monkeypatch.undo()


def test_a_bad_cell_in_a_column_not_read_never_raises(tmp_path):
    import seriessource.csvarrays as module
    path = tmp_path / "w.csv"
    path.write_text("a,b\n1,oops\n2,3\n")
    share = module.CsvShare()
    with ss.CsvColumn(path, "a").open("integer", share=share) as a, \
            ss.CsvColumn(path, "b").open("integer", share=share) as b:
        assert a.read_range(0, 2).tolist() == [1, 2]
        with pytest.raises(ss.SourceChangedError, match="line 2, column 'b'"):
            b.read_range(0, 2)
