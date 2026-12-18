"""Behaviour the second step-1 code review asked for."""

import hashlib
import io
import os
import threading

import h5py
import numpy as np
import pytest

import seriessource as ss
import seriessource.arrays  # noqa: F401  (ss.arrays)

B = ss.BLOCK_ROWS
import importlib
fetching = importlib.import_module("seriessource.fetching")


def _external_pair(tmp_path):
    other = tmp_path / "other.h5"
    with h5py.File(other, "w") as g:
        g.create_group("grp")["x"] = np.arange(2)
        g["y"] = np.arange(2)
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f["ext"] = h5py.ExternalLink(str(other), "/y")
        f["soft"] = h5py.SoftLink("/ext")
        f["grp"] = h5py.ExternalLink(str(other), "/grp")
    return path


@pytest.mark.parametrize("dataset", ["/ext", "/soft", "/grp/x"])
def test_every_route_to_another_hdf5_file_is_refused(tmp_path, dataset):
    path = _external_pair(tmp_path)
    with pytest.raises(ss.SourceChangedError, match="in another file"):
        ss.Hdf5(path, dataset).open()


def test_reader_identity_is_of_the_file_as_opened(tmp_path):
    path = tmp_path / "a.bin"
    path.write_bytes(np.arange(4, dtype="<i4").tobytes())
    spec = ss.Raw(path, "<i4")
    reader = spec.open()
    first = reader.identity()
    assert first == spec.identity()
    path.write_bytes(np.arange(4, 8, dtype="<i4").tobytes())
    os.utime(path, ns=(1, 1))  # a change the file's times show
    with pytest.raises(ss.SourceChangedError):
        reader.identity()  # rather than naming the new file's state
    reader.close()
    assert spec.identity() != first


def test_identity_fills_in_defaults(tmp_path):
    path = tmp_path / "a.bin"
    path.write_bytes(np.arange(4, dtype="<i4").tobytes())
    assert ss.Raw(path, "<i4").identity() == ss.Raw(path, "<i4", offset=0, stride=4).identity()
    # An unchecked array without rows is the whole file as it is, named by its
    # stat without opening it, so it differs from the same rows named outright.
    assert ss.Raw(path, "<i4").identity() != ss.Raw(path, "<i4", rows=(0, 4)).identity()
    h5 = tmp_path / "a.h5"
    with h5py.File(h5, "w") as f:
        f["x"] = np.arange(3)
    assert ss.Hdf5(h5, "x").checked().identity() == ss.Hdf5(h5, "//x/").checked().identity()
    assert ss.Hdf5(h5, "x").dataset == "/x"


def test_same_rows_give_the_same_check_as_the_file_grows(tmp_path):
    path = tmp_path / "a.bin"
    path.write_bytes(np.arange(100, dtype="<i4").tobytes())
    before = ss.Raw(path, "<i4", rows=(0, 100)).checked()
    with open(path, "ab") as handle:
        handle.write(np.arange(100, dtype="<i4").tobytes())
    after = ss.Raw(path, "<i4", rows=(0, 100)).checked()
    assert before == after and before.identity() == after.identity()


def test_tampered_download_is_not_trusted(isolated_downloads):
    data = b"0123456789"
    url = ss.Url("https://data.example/r.bin", hashlib.sha256(data).hexdigest(), len(data))
    ss.download_folder().mkdir(parents=True)
    ss.download_folder().joinpath(url.sha256).write_bytes(b"x" * len(data))
    isolated_downloads.opener = lambda u: io.BytesIO(data)
    with ss.Raw(url, "|u1").open() as array:
        assert bytes(array.read_range(0, 10)) == data


def test_download_folder_errors_are_seriessource_errors(tmp_path, isolated_downloads):
    data = b"01"
    url = ss.Url("https://data.example/r.bin", hashlib.sha256(data).hexdigest(), len(data))
    blocker = tmp_path / "file"
    blocker.write_text("")
    ss.downloads(folder=blocker)
    with pytest.raises(ss.SourceMissingError):
        ss.Raw(url, "|u1").open()
    locked = tmp_path / "ro"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        ss.downloads(folder=locked)
        if os.access(locked, os.W_OK):
            pytest.skip("running as a user who can write anywhere")
        with pytest.raises(ss.SourceMissingError):
            ss.Raw(url, "|u1").open()
    finally:
        locked.chmod(0o700)


def test_os_failures_are_seriessource_errors(tmp_path):
    with pytest.raises(ss.SourceMissingError):
        ss.Raw(tmp_path, "<f4").open()  # a folder
    with pytest.raises(ss.SourceMissingError):
        ss.Raw(tmp_path / "nothing", "<f4").identity()
    secret = tmp_path / "secret.bin"
    secret.write_bytes(b"\0" * 8)
    secret.chmod(0)
    try:
        if os.access(secret, os.R_OK):
            pytest.skip("running as a user who can read anything")
        with pytest.raises(ss.SourceMissingError, match="cannot be read"):
            ss.Raw(secret, "<f4").open()
        with pytest.raises(ss.SourceMissingError, match="cannot be read"):
            ss.Hdf5(secret, "/x").open()
    finally:
        secret.chmod(0o600)


def test_bad_strings_in_hdf5_are_seriessource_errors(tmp_path):
    path = tmp_path / "s.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("a", data=np.array([b"caf\xe9"]), dtype=h5py.string_dtype("ascii", 4))
    with ss.Hdf5(path, "/a").open() as names, pytest.raises(ss.SourceChangedError, match="could not be read"):
        names.read_strings(0, 1)
    with pytest.raises(ss.SourceChangedError):
        ss.Hdf5(path, "/a").checked()


@pytest.mark.parametrize("make", [lambda: ss.Url(5, "0" * 64, 1), lambda: ss.Url("https://a.example/x", 5, 1),
                                  lambda: ss.Path(None), lambda: ss.Path("")])
def test_bad_file_arguments(make):
    with pytest.raises(ss.SpecError):
        make()


@pytest.mark.parametrize("checked", [False, True])
def test_read_after_close_raises(ramp, checked):
    spec = ss.Npy(ramp)
    reader = (spec.checked() if checked else spec).open()
    reader.read_range(0, 5)
    reader.close()
    with pytest.raises(ss.Error, match="closed"):
        reader.read_range(0, 5)


def test_threads_reading_one_checked_reader(ramp):
    with ss.Npy(ramp).checked().open() as array:
        errors = []

        def work(seed):
            rng = np.random.default_rng(seed)
            for _ in range(200):
                start = int(rng.integers(0, 199_000))
                try:
                    np.testing.assert_array_equal(array.read_range(start, start + 1000), np.arange(start, start + 1000))
                except Exception as error:  # noqa: BLE001
                    errors.append(error)

        threads = [threading.Thread(target=work, args=(seed,)) for seed in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not errors


def test_evicted_block_that_changed_raises(ramp, monkeypatch):
    monkeypatch.setattr(ss.arrays, "_KEPT_BYTES", 1)  # keep one block
    with ss.Npy(ramp).checked().open() as array:
        array.read_range(0, 1)
        array.read_range(B, B + 1)  # block 0 is dropped
        data = np.load(ramp)
        stat = os.stat(ramp)
        data[0] = -1
        with open(ramp, "r+b") as handle:  # in place, same size
            handle.seek(len(open(ramp, "rb").read()) - data.nbytes)
            handle.write(data.tobytes())
        os.utime(ramp, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        array._core._stat = ss.arrays._stat(str(ramp))  # as if ctime had not moved
        with pytest.raises(ss.SourceChangedError, match="block 0"):
            array.read_range(0, 1)


def test_kept_blocks_are_bounded_by_size(ramp, monkeypatch):
    monkeypatch.setattr(ss.arrays, "_KEPT_BYTES", B * 8 * 2)
    with ss.Npy(ramp).checked().open() as array:
        for number in range(4):
            array.read_range(number * B, number * B + 1)
        assert list(array._core._kept) == [2, 3]


def test_strided_unchecked_read_stays_near_the_result_size(tmp_path, monkeypatch):
    import tracemalloc
    monkeypatch.setattr(ss.arrays, "_CHUNK_BYTES", 1 << 16)
    path = tmp_path / "wide.bin"
    rows, stride = 20_000, 400
    record = np.zeros((rows, stride // 4), dtype="<f4")
    record[:, 0] = np.arange(rows)
    path.write_bytes(record.tobytes())
    with ss.Raw(path, "<f4", stride=stride).open() as array:
        tracemalloc.start()
        values = array.read_range(0, rows)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    np.testing.assert_array_equal(values, np.arange(rows))
    assert peak < values.nbytes + (1 << 17) + 50_000


def test_big_endian_raw_reads_native(tmp_path):
    path = tmp_path / "a.bin"
    path.write_bytes(np.arange(5, dtype=">i8").tobytes())
    with ss.Raw(path, ">i8").open() as array:
        out = array.read_range(1, 4)
        assert out.dtype == np.dtype("int64") and out.dtype.isnative
        np.testing.assert_array_equal(out, [1, 2, 3])


def test_raw_dtype_and_check_must_agree(tmp_path):
    check = ss.BlockCheck("i4", 0, (ss.Block(10, "0" * 64),))
    with pytest.raises(ss.SpecError, match="cannot have a check"):
        ss.Raw("x.bin", "<f4", rows=(0, 10), check=check)


def test_iter_blocks_over_an_unaligned_checked_extent(ramp):
    rows = (B - 7, 3 * B + 5)
    with ss.Npy(ramp, rows=rows).checked().open() as array:
        got = np.concatenate(list(array.iter_blocks(10_000)))
    np.testing.assert_array_equal(got, np.arange(*rows))


def test_empty_checked_extent_at_a_block_boundary(ramp):
    with ss.Npy(ramp, rows=(B, B)).checked().open() as array:
        assert array.length == 0
        assert array.read_range(0, 0).dtype == np.float64


def test_kinds_are_registered():
    assert set(ss.arrays._KINDS) == {"hdf5", "npy", "raw", "csv"}
    assert isinstance(ss.Npy("a.npy"), ss.ArraySpec)
