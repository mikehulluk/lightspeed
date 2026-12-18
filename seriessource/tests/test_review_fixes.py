"""Behaviour the step-1 code review asked for."""

import io
import os
import subprocess
import sys
import warnings

import h5py
import numpy as np
import pytest

import seriessource as ss

B = ss.BLOCK_ROWS


def _same_times(path, stat):
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def test_in_place_rewrite_with_the_same_times_is_never_given_out(tmp_path, monkeypatch):
    """Once a block is verified its values are kept, so a same-size rewrite
    the file's times do not show cannot be handed out."""
    path = tmp_path / "a.bin"
    path.write_bytes(np.arange(10, dtype="<f8").tobytes())
    spec = ss.Raw(path, "<f8").checked()
    with spec.open() as array:
        np.testing.assert_array_equal(array.read_range(0, 3), [0, 1, 2])
        before = os.stat(path)
        with open(path, "r+b") as handle:
            handle.write(np.array([999.0], dtype="<f8").tobytes())
        _same_times(path, before)
        core = array._core
        monkeypatch.setattr(core, "_stat", ss.arrays._stat(str(path)))  # as if ctime had not moved either
        np.testing.assert_array_equal(array.read_range(0, 3), [0, 1, 2])
    with spec.open() as array, pytest.raises(ss.SourceChangedError, match="block 0"):
        array.read_range(0, 1)


def test_scattered_reads_hash_each_block_once(ramp, monkeypatch):
    spec = ss.Npy(ramp).checked()
    calls = []
    original = ss.arrays.hash_values
    monkeypatch.setattr(ss.arrays, "hash_values", lambda v: (calls.append(len(v)), original(v))[1])
    with spec.open() as array:
        for row in range(0, 200_000, 997):
            array.read_range(row, row + 1)
    assert len(calls) == 4


def test_short_read_raises_without_a_check(tmp_path):
    path = tmp_path / "a.bin"
    path.write_bytes(np.arange(10, dtype="<i4").tobytes())
    with ss.Raw(path, "<i4", rows=(0, 10)).open() as array:
        core = array._core
        with open(path, "r+b") as handle:
            handle.truncate(20)
        core._stat = ss.arrays._stat(str(path))  # as if the truncation slipped past the stat
        with pytest.raises(ss.SourceChangedError, match="gave 5"):
            array.read_range(0, 10)


def test_checked_of_a_checked_spec_verifies_rather_than_rechecks(ramp):
    spec = ss.Npy(ramp).checked()
    assert spec.checked() is spec
    data = np.load(ramp)
    data[3] = -1
    np.save(ramp, data)
    with pytest.raises(ss.SourceChangedError, match="block 0"):
        spec.checked()


def test_hdf5_external_storage_is_refused(tmp_path):
    raw = tmp_path / "ext.bin"
    raw.write_bytes(np.arange(10, dtype="<i4").tobytes())
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("x", shape=(10,), dtype="<i4", external=[(str(raw), 0, h5py.h5f.UNLIMITED)])
        other = tmp_path / "other.h5"
        with h5py.File(other, "w") as g:
            g["y"] = np.arange(3)
        f["link"] = h5py.ExternalLink(str(other), "/y")
    with pytest.raises(ss.SourceChangedError, match="other files"):
        ss.Hdf5(path, "/x").open()
    with pytest.raises(ss.SourceChangedError, match="links to another file"):
        ss.Hdf5(path, "/link").open()


def test_hdf5_change_after_open_raises(tmp_path):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("x", data=np.arange(10), maxshape=(None,))
    with ss.Hdf5(path, "/x", rows=(0, 10)).open() as array:
        os.utime(path, ns=(1, 1))  # h5py would not see a growth, so any change raises
        with pytest.raises(ss.SourceChangedError, match="changed after"):
            array.read_range(0, 1)


def test_not_an_hdf5_file(tmp_path):
    path = tmp_path / "a.h5"
    path.write_bytes(b"hello")
    with pytest.raises(ss.SourceChangedError, match="not an HDF5 file"):
        ss.Hdf5(path, "/x").open()


@pytest.mark.parametrize("version", [(1, 0), (2, 0), (3, 0)])
def test_npy_versions_and_big_endian(tmp_path, version):
    path = tmp_path / "a.npy"
    values = np.arange(5, dtype=">f4")
    with open(path, "wb") as handle:
        np.lib.format.write_array(handle, values, version=version)
    with ss.Npy(path).open() as array:
        assert array.dtype == np.dtype("float32")
        out = array.read_range(0, 5)
        assert out.dtype == array.dtype
        np.testing.assert_array_equal(out, [0, 1, 2, 3, 4])


def test_no_handle_leaks_when_opening_fails(tmp_path):
    path = tmp_path / "short.npy"
    np.save(path, np.arange(100.0))
    path.write_bytes(path.read_bytes()[:-8])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ResourceWarning)
        with pytest.raises(ss.SourceChangedError, match="shorter"):
            ss.Npy(path).open()
        import gc
        gc.collect()


def test_booleans_are_uint8_and_only_0_or_1(tmp_path):
    good, bad = tmp_path / "good.bin", tmp_path / "bad.bin"
    good.write_bytes(b"\x01\x00\x01")
    bad.write_bytes(b"\x02\x00\x01")
    with ss.Raw(good, "|b1").open() as array:
        assert array.dtype == np.uint8
        np.testing.assert_array_equal(array.read_range(0, 3), [1, 0, 1])
    with ss.Raw(bad, "|b1").open() as array, pytest.raises(ss.SourceChangedError, match="neither 0 nor 1"):
        array.read_range(0, 3)


def test_string_field_and_column(tmp_path):
    path = tmp_path / "s.h5"
    compound = np.zeros(2, dtype=[("t", "<f8"), ("name", "S5")])
    compound["name"] = [b"ab", b"cde"]
    with h5py.File(path, "w") as f:
        f["c"] = compound
        f["grid"] = np.array([["a", "b"], ["c", "d"]], dtype=h5py.string_dtype())
    with ss.Hdf5(path, "/c", field="name").open() as names:
        assert list(names.read_strings(0, 2)) == ["ab", "cde"]
    with ss.Hdf5(path, "/grid", column=1).open() as grid:
        assert list(grid.read_strings(0, 2)) == ["b", "d"]


@pytest.mark.parametrize("dtype", ["f4", "float32", "?", "<U3", "<f16"])
def test_raw_dtype_needs_byte_order_and_a_plain_type(dtype):
    with pytest.raises(ss.SpecError):
        ss.Raw("x.bin", dtype)


@pytest.mark.parametrize("kwargs", [{"offset": 1.5}, {"stride": True}, {"offset": -1}])
def test_raw_offsets_are_whole_numbers(kwargs):
    with pytest.raises(ss.SpecError):
        ss.Raw("x.bin", "<f4", **kwargs)


def test_hdf5_column_must_be_a_number():
    with pytest.raises(ss.SpecError):
        ss.Hdf5("x.h5", "/x", column=True)


def test_block_sha256_must_be_hex():
    with pytest.raises(ss.SpecError):
        ss.Block(10, "nothex")


def test_extents_at_block_boundaries(ramp):
    for rows in [(B, 2 * B), (B, B), (2 * B - 1, 2 * B + 1), (200_000, 200_000), (3 * B, 200_000)]:
        spec = ss.Npy(ramp, rows=rows).checked()
        with spec.open() as array:
            np.testing.assert_array_equal(array.read_range(0, array.length), np.arange(*rows))
        assert ss.array_from_json(spec.to_json()) == spec


def test_iter_blocks_size(ramp):
    with ss.Npy(ramp).open() as array:
        with pytest.raises(ValueError):
            list(array.iter_blocks(0))
        with pytest.raises(IndexError):
            array.read_range(True, 3)


def test_unknown_file_fields():
    with pytest.raises(ss.SpecError, match="no field 'sha256'"):
        ss.array_from_json({"kind": "npy", "file": {"kind": "path", "path": "a", "sha256": "0" * 64}})


@pytest.mark.skipif(os.name == "nt", reason="a drive path is valid on Windows")
def test_windows_drive_path_raises_elsewhere():
    with pytest.raises(ss.SpecError, match="drive"):
        ss.array_from_json({"kind": "npy", "file": {"kind": "path", "path": "C:/data/a.npy"}}, base="/tmp")


def test_reader_identity(ramp):
    spec = ss.Npy(ramp).checked()
    with spec.open() as array:
        assert isinstance(array, ss.IdentifiedArray)
        assert array.identity() == spec.identity()


# --- downloads --------------------------------------------------------------


def _url(tmp_path):
    import hashlib
    data = b"0123456789"
    return data, ss.Url("https://data.example/r.bin", hashlib.sha256(data).hexdigest(), len(data))


def test_incomplete_read_leaves_no_part(tmp_path, isolated_downloads):
    import http.client
    data, url = _url(tmp_path)

    class Broken(io.BytesIO):
        def read(self, n=-1):
            raise http.client.IncompleteRead(b"01")

    isolated_downloads.opener = lambda u: Broken()
    with pytest.raises(ss.SourceMissingError):
        ss.Raw(url, "|u1").open()
    assert not list(ss.download_folder().glob("*.part"))


def test_redirects_are_checked(isolated_downloads):
    from seriessource.fetching import _CheckedRedirects
    import urllib.request
    handler = _CheckedRedirects()
    request = urllib.request.Request("https://data.example/r.bin")
    with pytest.raises(ss.SourceMissingError, match="not https"):
        handler.redirect_request(request, None, 302, "Found", {}, "http://evil.example/r.bin")
    ss.downloads(block=["evil.example"])
    with pytest.raises(ss.SourceMissingError, match="blocked"):
        handler.redirect_request(request, None, 302, "Found", {}, "https://evil.example/r.bin")


def test_allow_can_be_reset(isolated_downloads):
    ss.downloads(allow=["a.example"])
    assert isolated_downloads.allow == ("a.example",)
    ss.downloads(allow=None)
    assert isolated_downloads.allow is None


def test_wrong_size_cached_file_is_downloaded_again(tmp_path, isolated_downloads):
    data, url = _url(tmp_path)
    ss.download_folder().mkdir(parents=True)
    ss.download_folder().joinpath(url.sha256).write_bytes(b"short")
    isolated_downloads.opener = lambda u: io.BytesIO(data)
    with ss.Raw(url, "|u1").open() as array:
        np.testing.assert_array_equal(array.read_range(0, 2), [48, 49])


def test_two_processes_download_once(tmp_path):
    script = tmp_path / "fetch.py"
    log = tmp_path / "log"
    data, url = _url(tmp_path)
    script.write_text(f"""
import io, sys, time, importlib
import seriessource as ss
m = importlib.import_module("seriessource.fetching")
def opener(u):
    open({str(log)!r}, "a").write("x")
    time.sleep(0.5)
    return io.BytesIO({data!r})
m._settings.opener = opener
ss.downloads(folder={str(tmp_path / 'dl')!r})
ss.Raw(ss.Url({url.url!r}, {url.sha256!r}, {url.size_bytes}), "|u1").open().close()
""")
    procs = [subprocess.Popen([sys.executable, str(script)]) for _ in range(2)]
    assert all(p.wait() == 0 for p in procs)
    assert log.read_text() == "x"
