"""A recording keeps few readers open, and one CSV's columns share a file
handle (doc/seriessource.md, section 13.2)."""

import os
import time

import numpy as np
import pytest

import seriessource as ss
from seriessource.reading import MAX_OPEN_READERS


def _many_parts(folder, count, checked=False):
    parts = []
    for number in range(count):
        np.save(folder / f"p{number:03d}.npy", np.arange(10, dtype=np.float64) + 100 * number)
        parts.append(ss.Part(arrays={"y": ss.Npy(folder / f"p{number:03d}.npy")},
                             start_row=10 * number if number else None))
    spec = ss.RecordingSpec(id="many", tables=[ss.Table("t", ss.RegularTime(step="1 s"),
                                                        [ss.Column("y", "double")], parts)])
    return spec.checked() if checked else spec


def _open_files():
    return len(os.listdir("/proc/self/fd"))


def test_at_most_64_readers_are_open(tmp_path):
    spec = _many_parts(tmp_path, 3 * MAX_OPEN_READERS)
    with spec.open() as recording:
        parts = list(recording.table("t").parts())
        for part in parts:
            assert part.arrays["y"].read_range(0, 2)[0] == 100 * part.number
            assert recording.open_readers <= MAX_OPEN_READERS
        assert recording.open_readers == MAX_OPEN_READERS
        # Those closed are opened again, and give the same values.
        for part in parts:
            assert part.arrays["y"].read_range(9, 10)[0] == 100 * part.number + 9
        assert recording.open_readers == MAX_OPEN_READERS
    assert recording.open_readers == 0


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="counts open files through /proc")
def test_the_files_open_are_capped_too(tmp_path):
    spec = _many_parts(tmp_path, 3 * MAX_OPEN_READERS)
    before = _open_files()
    with spec.open() as recording:
        for part in recording.table("t").parts():
            part.arrays["y"].read_range(0, 1)
        assert _open_files() - before <= MAX_OPEN_READERS
    assert _open_files() == before


def test_a_reader_opened_again_must_find_its_file_as_it_was(tmp_path):
    spec = _many_parts(tmp_path, MAX_OPEN_READERS + 1)
    with spec.open() as recording:
        parts = list(recording.table("t").parts())
        first = parts[0].arrays["y"]
        first.read_range(0, 1)
        for part in parts[1:]:  # closes the first part's reader
            part.arrays["y"].read_range(0, 1)
        time.sleep(0.01)
        np.save(tmp_path / "p000.npy", np.arange(10, dtype=np.float64) - 1)  # an unchecked file edited
        with pytest.raises(ss.SourceChangedError, match="since it was first opened"):
            first.read_range(0, 1)


def test_a_checked_reader_opened_again_is_checked_again(tmp_path):
    spec = _many_parts(tmp_path, MAX_OPEN_READERS + 1, checked=True)
    with spec.open() as recording:
        parts = list(recording.table("t").parts())
        first = parts[0].arrays["y"]
        first.read_range(0, 1)
        for part in parts[1:]:
            part.arrays["y"].read_range(0, 1)
        values = np.arange(10, dtype=np.float64)
        values[3] = -1
        np.save(tmp_path / "p000.npy", values)
        with pytest.raises(ss.SourceChangedError) as raised:
            first.read_range(0, 1)
        assert raised.value.block == 0


def test_a_closed_recordings_sources_cannot_be_read(tmp_path):
    spec = _many_parts(tmp_path, 2)
    with spec.open() as recording:
        source = next(recording.table("t").parts()).arrays["y"]
    with pytest.raises(ss.Error, match="closed"):
        source.read_range(0, 1)


def _csv(folder):
    (folder / "trial.csv").write_text("t,a,b,c\n" + "".join(f"{i},{i},{2 * i},{i % 2}\n" for i in range(100)))
    return ss.from_csv(folder / "trial.csv", time="t", unit="s", status={"a": "c"})


@pytest.mark.parametrize("checked", [False, True])
def test_the_columns_of_one_csv_share_one_file_handle(tmp_path, checked):
    spec = _csv(tmp_path)
    spec = spec.checked() if checked else spec
    with spec.open() as recording:
        part = next(recording.table_of("a").parts())
        sources = [part.arrays["t"], part.arrays["a"], part.arrays["b"], part.status["a"]]
        for source in sources:
            source.read_range(0, 3)
        handles = {id(source._inner._core._handle) for source in sources}
        assert len(handles) == 1
        assert part.arrays["b"].read_range(0, 3).tolist() == [0.0, 2.0, 4.0]


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="counts open files through /proc")
def test_one_csv_is_one_open_file(tmp_path):
    spec = _csv(tmp_path)
    before = _open_files()
    with spec.open() as recording:
        part = next(recording.table_of("a").parts())
        for name in ("t", "a", "b"):
            part.arrays[name].read_range(0, 3)
        part.status["a"].read_range(0, 3)
        assert _open_files() - before == 1
    assert _open_files() == before


def test_a_shared_handle_stays_open_until_its_last_column_closes(tmp_path):
    spec = _csv(tmp_path)
    with spec.open() as recording:
        part = next(recording.table_of("a").parts())
        a, b = part.arrays["a"], part.arrays["b"]
        a.read_range(0, 3)
        b.read_range(0, 3)
        handle = b._inner._core._handle
        a.close()
        assert not handle.closed
        assert b.read_range(3, 5).tolist() == [6.0, 8.0]
        b.close()
        assert not handle.closed  # the time column, opened to count the rows, has it too
        part.arrays["t"].close()
        assert handle.closed
