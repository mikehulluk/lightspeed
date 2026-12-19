"""Blocks read once: a CSV header, `checked` and scan giving the same blocks,
`after` rereading a short block once."""

import numpy as np

import seriessource as ss
from seriessource import after as after_module
from seriessource.csvarrays import read_header

B = ss.BLOCK_ROWS


def test_read_header(tmp_path):
    path = tmp_path / "x.csv"
    path.write_bytes(b"\xef\xbb\xbf# made by a logger\na,\"b,c\"\nunits,N\n1,2\n")
    end, names = read_header(path, ss.CsvFormat(skip_lines=1, skip_after_header=1))
    assert names == ["a", "b,c"] and path.read_bytes()[end:] == b"1,2\n"
    assert read_header(path, ss.CsvFormat(header=False)) == (3, None)


def test_checked_and_scan_give_the_same_blocks(tmp_path):
    """checked() and a template's scan make blocks by different code: they
    must agree, block for block."""
    csv = tmp_path / "run-1.csv"
    csv.write_text("v,w\n" + "".join(f"{i},{-i}\n" for i in range(2 * B + 123)))
    raw = tmp_path / "run-1.raw"
    raw.write_bytes(np.arange(2 * B + 123, dtype="<f4").tobytes())
    columns = [ss.Column("v", "double"), ss.Column("w", "double"), ss.Column("r", "double")]
    template = ss.RecordingSpecTemplate(
        files=ss.Glob(str(tmp_path / "run-*.csv")), id="rig",
        tables=[ss.TableTemplate("t", columns=columns, part=ss.Part(arrays={
            "v": ss.Csv(ss.FILE, "v"), "w": ss.Csv(ss.FILE, "w"),
            "r": ss.Raw(ss.FilePattern("{dir}/{stem}.raw"), "<f4")}))])
    scanned = template.scan()
    checked = ss.RecordingSpec("rig", tables=[ss.Table("t", columns=columns, parts=[ss.Part(arrays={
        "v": ss.Csv(csv, "v"), "w": ss.Csv(csv, "w"), "r": ss.Raw(raw, "<f4")})])]).checked()
    assert checked.tables[0].parts[0].arrays == scanned.tables[0].parts[0].arrays
    assert checked.tables[0].parts[0].row_count == scanned.tables[0].parts[0].row_count


def test_after_rereads_a_csvs_short_block_once(tmp_path, monkeypatch):
    path = tmp_path / "run-1.csv"
    names = [f"c{n}" for n in range(20)]
    path.write_text(",".join(names) + "\n" + "".join(",".join(["1"] * 20) + "\n" for _ in range(10)))
    template = ss.RecordingSpecTemplate(
        files=ss.Glob(str(tmp_path / "run-*.csv")), updates="append", id="rig",
        tables=[ss.TableTemplate("t", columns=[ss.Column(n, "double") for n in names],
                                 part=ss.Part(arrays={n: ss.Csv(ss.FILE, n) for n in names}))])
    first = template.scan()
    with open(path, "a") as out:
        out.write(",".join(["2"] * 20) + "\n")
    later = template.scan(since=first)
    reads = []
    real = after_module._pread
    monkeypatch.setattr(after_module, "_pread", lambda *a, **k: reads.append(a) or real(*a, **k))
    new = later.after(first)
    assert len(reads) == 1 and new.tables[0].parts[0].row_count == 1
