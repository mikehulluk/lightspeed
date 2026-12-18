import hashlib
import io

import numpy as np
import pytest

import seriessource as ss


def _payload(tmp_path):
    path = tmp_path / "remote.npy"
    np.save(path, np.arange(10, dtype=np.int64))
    data = path.read_bytes()
    return data, ss.Url("https://data.example/remote.npy", hashlib.sha256(data).hexdigest(), len(data))


def test_download_then_read(tmp_path, isolated_downloads):
    data, url = _payload(tmp_path)
    calls = []
    isolated_downloads.opener = lambda u: (calls.append(u), io.BytesIO(data))[1]
    with ss.Npy(url).open() as array:
        np.testing.assert_array_equal(array.read_range(0, 3), [0, 1, 2])
    with ss.Npy(url).open():
        pass
    assert calls == [url.url]  # downloaded once
    assert ss.download_folder().joinpath(url.sha256).is_file()


def test_wrong_bytes_are_not_kept(tmp_path, isolated_downloads):
    data, url = _payload(tmp_path)
    isolated_downloads.opener = lambda u: io.BytesIO(data[:-1] + b"x")
    with pytest.raises(ss.SourceChangedError, match="sha256"):
        ss.Npy(url).open()
    assert not any(ss.download_folder().iterdir()) or all(p.suffix == ".lock" for p in ss.download_folder().iterdir())


def test_downloads_off(tmp_path):
    _data, url = _payload(tmp_path)
    ss.downloads("never")
    with pytest.raises(ss.SourceMissingError, match="downloads are off"):
        ss.Npy(url).open()


def test_blocked_and_allowed_hosts(tmp_path, isolated_downloads):
    data, url = _payload(tmp_path)
    isolated_downloads.opener = lambda u: io.BytesIO(data)
    ss.downloads(block=["data.example"])
    with pytest.raises(ss.SourceMissingError, match="blocked"):
        ss.Npy(url).open()
    ss.downloads(block=[], allow=["other.example"])
    with pytest.raises(ss.SourceMissingError, match="not among"):
        ss.Npy(url).open()


def test_url_identity_is_its_sha256(tmp_path):
    _data, url = _payload(tmp_path)
    moved = ss.Url("https://mirror.example/r.npy", url.sha256, url.size_bytes)
    assert ss.Npy(url).identity() == ss.Npy(moved).identity()
