import os

import pytest

import seriessource as ss
from seriessource.files import file_from_json, file_to_json

SHA = "0" * 64


def test_path_is_made_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert ss.Path("run.h5").path == str(tmp_path / "run.h5")


def test_path_written_relative_to_base_and_read_back(tmp_path):
    file = ss.Path(tmp_path / "data" / "run.h5")
    obj = file_to_json(file, base=tmp_path)
    assert obj == {"kind": "path", "path": "data/run.h5"}
    assert file_from_json(obj, base=tmp_path) == file


def test_self(tmp_path):
    holder = tmp_path / "run.h5"
    assert file_to_json(ss.Path(holder), self_path=holder) == {"kind": "self"}
    assert file_from_json({"kind": "self"}, self_path=holder) == ss.Path(holder)
    assert file_from_json({"kind": "self"}) is ss.SELF


@pytest.mark.parametrize("url", ["http://example.org/x", "https:///x", "https://user:pw@example.org/x"])
def test_bad_urls(url):
    with pytest.raises(ss.SpecError):
        ss.Url(url, SHA, 1)


def test_url_needs_full_sha256():
    with pytest.raises(ss.SpecError):
        ss.Url("https://example.org/x", "abc", 1)


def test_unknown_kind():
    with pytest.raises(ss.SpecError):
        file_from_json({"kind": "ftp"})
