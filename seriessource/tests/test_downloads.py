"""Downloads (doc/seriessource.md, section 5.5): one folder, trust, hosts,
modes, `ss.downloads.fetch` and its retries. Every request goes to the local server
(tests/localserver.py), which answers for any host over plain HTTP."""

import hashlib
import importlib
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
from filelock import FileLock
from localserver import Reply

import seriessource as ss

fetching = importlib.import_module("seriessource.fetching")

URL = "https://data.example.org/runs/r.npy"


def _npy(tmp_path, n=10):
    path = tmp_path / "source.npy"
    np.save(path, np.arange(n, dtype=np.int64))
    return path.read_bytes()


def _url(data, url=URL):
    return ss.Url(url, hashlib.sha256(data).hexdigest(), len(data))


def _gets(server, url=URL):
    return [seen for seen in server.seen if seen.method == "GET" and seen.path == url.split(".org", 1)[1]]


# ---------------------------------------------------------------- the folder and trust


def test_a_download_is_kept_by_digest_and_fetched_once(tmp_path, server, isolated_downloads):
    data = _npy(tmp_path)
    url = _url(data)
    server.route("GET", URL, Reply(200, data))
    with ss.Npy(url).open() as array:
        np.testing.assert_array_equal(array.read(0, 3), [0, 1, 2])
    with ss.Npy(url).open():
        pass
    assert len(_gets(server)) == 1
    folder = isolated_downloads.folder
    assert ss.downloads.folder() == folder
    assert sorted(p.name for p in folder.iterdir()) == [url.sha256, f"{url.sha256}.lock"]
    assert (folder / url.sha256).read_bytes() == data
    assert server.seen[0].headers["User-Agent"] == "seriessource"


@pytest.mark.parametrize(("served", "match"), [
    (b"y" * 100, "sha256"), (b"x" * 99, "gave 99 bytes, not the 100"), (b"x" * 101, "larger than")])
def test_wrong_bytes_are_never_kept(server, isolated_downloads, served, match):
    url = _url(b"x" * 100)
    server.route("GET", URL, Reply(200, served))
    with pytest.raises(ss.SourceChangedError, match=match):
        ss.downloads.fetch([url])
    assert [p.suffix for p in isolated_downloads.folder.iterdir()] == [".lock"]


def test_a_copy_is_trusted_by_its_size_and_its_blocks_checked_as_read(tmp_path, server, isolated_downloads):
    data = np.arange(1000, dtype="<i4").tobytes()
    local = tmp_path / "a.bin"
    local.write_bytes(data)
    checked = ss.Raw(local, "<i4").checked()
    url = _url(data)
    spec = ss.Raw(url, "<i4", rows=checked.rows, check=checked.check)
    folder = isolated_downloads.folder
    folder.mkdir()
    (folder / url.sha256).write_bytes(b"\0" * len(data))  # the right size, the wrong bytes
    with spec.open() as array:
        with pytest.raises(ss.SourceChangedError):
            array.read(0, 10)
    assert server.seen == []  # trusted by size: not hashed, not fetched again


def test_without_block_checks_a_copy_is_hashed_whole_once_per_process(server, isolated_downloads):
    data = b"0123456789"
    url = _url(data)
    server.route("GET", URL, Reply(200, data))
    folder = isolated_downloads.folder
    folder.mkdir()
    (folder / url.sha256).write_bytes(b"x" * len(data))  # tampered: hashed, then fetched again
    with ss.Raw(url, "|u1").open() as array:
        assert bytes(array.read(0, 10)) == data
    assert len(_gets(server)) == 1
    assert len(fetching._confirmed) == 1
    ss.Raw(url, "|u1").open().close()
    assert len(_gets(server)) == 1


def test_a_copy_of_the_wrong_size_is_fetched_again(server, isolated_downloads):
    data = b"0123456789"
    url = _url(data)
    server.route("GET", URL, Reply(200, data))
    isolated_downloads.folder.mkdir()
    (isolated_downloads.folder / url.sha256).write_bytes(b"short")
    assert not url.downloaded()
    with ss.Raw(url, "|u1").open() as array:
        np.testing.assert_array_equal(array.read(0, 2), [48, 49])
    assert url.downloaded()


def test_delete_downloads_empties_the_folder_but_for_one_in_progress(server, isolated_downloads):
    one, two = _url(b"one"), _url(b"two", "https://data.example.org/two")
    server.route("GET", URL, Reply(200, b"one"))
    server.route("GET", "https://data.example.org/two", Reply(200, b"two"))
    ss.downloads.fetch([one, two])
    folder = isolated_downloads.folder
    (folder / f"{two.sha256}.part").write_bytes(b"t")
    (folder / "notes.txt").write_text("not ours")
    with FileLock(str(folder / f"{two.sha256}.lock")):
        assert ss.downloads.delete_all() == 1
    assert sorted(p.name for p in folder.iterdir()) == sorted(
        [f"{one.sha256}.lock", two.sha256, f"{two.sha256}.part", f"{two.sha256}.lock", "notes.txt"])
    assert ss.downloads.delete_all() == 2
    assert not one.downloaded() and not two.downloaded()


def test_delete_downloads_without_a_folder():
    assert ss.downloads.delete_all() == 0


def test_two_processes_download_once(tmp_path, server, isolated_downloads):
    data = b"z" * 100_000
    url = _url(data)
    server.route("GET", URL, Reply(200, data, delay=0.5))
    script = tmp_path / "fetch.py"
    script.write_text(f"""
import sys
sys.path.insert(0, {str(pathlib.Path(__file__).parent)!r})
import localserver
import seriessource as ss
localserver.install({server.port})
ss.Raw(ss.Url({url.url!r}, {url.sha256!r}, {url.size_bytes}), "|u1").open().close()
""")
    env = {**os.environ, "SERIESSOURCE_DOWNLOADS": str(isolated_downloads.folder),
           "XDG_CONFIG_HOME": str(tmp_path / "config")}
    procs = [subprocess.Popen([sys.executable, str(script)], env=env) for _ in range(2)]
    assert all(p.wait(timeout=60) == 0 for p in procs)
    assert len(_gets(server)) == 1
    assert url.downloaded()


def test_waiting_for_another_process_can_be_cancelled(server, isolated_downloads):
    url = _url(b"data")
    isolated_downloads.folder.mkdir()
    with FileLock(str(isolated_downloads.folder / f"{url.sha256}.lock")):
        with pytest.raises(ss.DownloadCancelled):
            ss.downloads.fetch(url, cancelled=lambda: True)
    assert server.seen == []


def test_a_broken_connection_keeps_nothing(server, isolated_downloads):
    server.route("GET", URL, Reply(200, b"01", {"Content-Length": "10"}))
    with pytest.raises(ss.SourceMissingError, match="Could not download"):
        ss.downloads.fetch(_url(b"0123456789"))
    assert not list(isolated_downloads.folder.glob("*.part"))


def test_url_identity_needs_no_download():
    url = _url(b"abc")
    assert ss.Npy(url).identity() == ss.Npy(ss.Url("https://mirror.example/x.npy", url.sha256, 3)).identity()


# ---------------------------------------------------------------- hosts


def test_host_decisions_persist_in_the_config_folder(isolated_downloads):
    assert ss.downloads.decisions() == {}
    ss.downloads.decide("Data.Example.ORG.", "allow")
    ss.downloads.decide("https://bücher.example.org/x.npy", "block")
    assert ss.downloads.decisions() == {"data.example.org": "allow", "xn--bcher-kva.example.org": "block"}
    assert json.loads(isolated_downloads.hosts.read_text()) == {
        "allowed": ["data.example.org"], "blocked": ["xn--bcher-kva.example.org"]}
    ss.downloads.decide("data.example.org", "block")
    assert ss.downloads.decisions()["data.example.org"] == "block"
    ss.downloads.decide("data.example.org", None)
    assert "data.example.org" not in ss.downloads.decisions()
    # Exact hosts: a parent decides nothing for its subdomains.
    ss.downloads.decide("example.org", "block")
    assert fetching._decision("data.example.org") is None


def test_blocked_wins_over_allowed(isolated_downloads):
    isolated_downloads.hosts.parent.mkdir(parents=True)
    isolated_downloads.hosts.write_text('{"allowed": ["a.example"], "blocked": ["a.example"]}')
    assert ss.downloads.decisions() == {"a.example": "block"}


@pytest.mark.parametrize("text", ["[]", "{", '{"allowed": ["A.example"]}', '{"trusted": []}', '{"blocked": [1]}'])
def test_a_hosts_file_that_is_wrong_raises(isolated_downloads, text):
    isolated_downloads.hosts.parent.mkdir(parents=True)
    isolated_downloads.hosts.write_text(text)
    with pytest.raises(ss.Error, match="not a hosts file"):
        ss.downloads.decisions()


@pytest.mark.parametrize(("host", "decision"), [("not a host", "allow"), ("a.example", "trust"), ("", None)])
def test_a_wrong_decision_raises(host, decision):
    with pytest.raises(ValueError):
        ss.downloads.decide(host, decision)


# ---------------------------------------------------------------- modes


def test_modes():
    assert ss.downloads.mode() == "auto"
    assert ss.downloads.mode("never") == "never" == ss.downloads.mode()
    with pytest.raises(ValueError, match="mode"):
        ss.downloads.mode("sometimes")


def test_auto_fetches_from_undecided_and_allowed_hosts_never_blocked_ones(server):
    data = b"0123456789"
    server.route("GET", URL, Reply(200, data))
    ss.downloads.decide("data.example.org", "block")
    with pytest.raises(ss.DownloadRefused, match="blocked") as caught:
        ss.Raw(_url(data), "|u1").open()
    assert caught.value.reason == "blocked" and caught.value.url == URL
    assert isinstance(caught.value, ss.SourceMissingError)
    assert server.seen == []  # a blocked host is never contacted
    ss.downloads.decide("data.example.org", None)
    ss.Raw(_url(data), "|u1").open().close()
    assert len(server.seen) == 1


def test_allowed_fetches_only_from_allowed_hosts(server):
    data = b"0123456789"
    server.route("GET", URL, Reply(200, data))
    ss.downloads.mode("allowed")
    for decision, reason in ((None, "undecided"), ("block", "blocked")):
        ss.downloads.decide("data.example.org", decision)
        with pytest.raises(ss.DownloadRefused) as caught:
            ss.Raw(_url(data), "|u1").open()
        assert caught.value.reason == reason
    assert server.seen == []
    ss.downloads.decide("data.example.org", "allow")
    ss.Raw(_url(data), "|u1").open().close()
    assert len(server.seen) == 1


def test_never_reads_what_is_downloaded_and_raises_for_the_rest(server):
    data = b"0123456789"
    url = _url(data)
    server.route("GET", URL, Reply(200, data))
    ss.downloads.mode("never")
    with pytest.raises(ss.NotDownloaded, match="not downloaded") as caught:
        ss.Raw(url, "|u1").open()
    error = caught.value
    assert (error.url, error.size_bytes, error.host) == (URL, 10, "data.example.org")
    assert isinstance(error, ss.SourceMissingError) and server.seen == []
    # Fetching on purpose works in any mode, from an undecided host too.
    assert ss.downloads.fetch([url]) == [ss.downloads.folder() / url.sha256]
    with ss.Raw(url, "|u1").open() as array:
        assert bytes(array.read(0, 10)) == data


def test_fetch_never_contacts_a_blocked_host(server):
    ss.downloads.decide("data.example.org", "block")
    with pytest.raises(ss.DownloadRefused):
        ss.downloads.fetch([_url(b"x")])
    assert server.seen == []


def test_fetch_takes_urls_only():
    with pytest.raises(ss.SpecError, match="ss.Url"):
        ss.downloads.fetch(["https://data.example.org/x"])


# ---------------------------------------------------------------- redirects


def test_a_redirect_is_followed_to_an_https_host_that_is_not_blocked(server):
    data = b"0123456789"
    server.route("GET", URL, Reply(302, b"", {"Location": "https://store.example.com/o?sig=1"}))
    server.route("GET", "https://store.example.com/o", Reply(200, data))
    assert ss.downloads.fetch(_url(data))[0].read_bytes() == data


@pytest.mark.parametrize("target", ["http://data.example.org/plain", "https://user:pw@data.example.org/x"])
def test_a_redirect_off_https_is_refused(server, target):
    server.route("GET", URL, Reply(302, b"", {"Location": target}))
    with pytest.raises(ss.DownloadRefused, match="not https") as caught:
        ss.downloads.fetch(_url(b"x"))
    assert caught.value.reason == "not https" and caught.value.url == URL


def test_a_redirect_to_a_blocked_host_is_refused(server):
    ss.downloads.decide("evil.example.net", "block")
    server.route("GET", URL, Reply(307, b"", {"Location": "https://evil.example.net/x"}))
    with pytest.raises(ss.DownloadRefused, match="redirected to https://evil.example.net/x") as caught:
        ss.downloads.fetch(_url(b"x"))
    assert caught.value.reason == "blocked"
    assert [seen.host for seen in server.seen] == ["data.example.org"]


# ---------------------------------------------------------------- answers, retries, progress, cancel


@pytest.mark.parametrize("status", [403, 404])
def test_no_access(server, status):
    server.route("GET", URL, Reply(status))
    with pytest.raises(ss.NoAccess, match=f"does not let you read {URL}") as caught:
        ss.downloads.fetch(_url(b"x"))
    assert caught.value.status == status and isinstance(caught.value, ss.SourceMissingError)


def test_409_is_a_changed_source(server):
    server.route("GET", URL, Reply(409, {"error": "superseded"}))
    with pytest.raises(ss.SourceChangedError, match="has changed on data.example.org"):
        ss.downloads.fetch(_url(b"x"))


def test_other_failures_are_missing_sources(server):
    server.route("GET", URL, Reply(500))
    with pytest.raises(ss.SourceMissingError, match="HTTP 500"):
        ss.downloads.fetch(_url(b"x"))


@pytest.mark.parametrize("status", [429, 503])
def test_retry_after_is_waited_out(server, isolated_downloads, status):
    data = b"0123456789"
    replies = [Reply(status, b"", {"Retry-After": "2"}), Reply(200, data)]
    server.route("GET", URL, lambda seen: replies.pop(0))
    waits = []
    ss.downloads.fetch(_url(data), on_wait=lambda *args: waits.append(args))
    assert waits == [(URL, 2.0, 1)]
    assert sum(isolated_downloads.slept) == pytest.approx(2.0)


def test_retry_after_as_an_http_date():
    assert fetching.parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT") == 0.0
    assert fetching.parse_retry_after("7") == 7.0
    assert fetching.parse_retry_after("soon") is None


def test_busy_gives_up_after_three_tries(server):
    server.route("GET", URL, Reply(503, b"", {"Retry-After": "1"}))
    with pytest.raises(ss.RetryLater, match="busy") as caught:
        ss.downloads.fetch(_url(b"x"))
    assert caught.value.seconds == 1.0 and len(_gets(server)) == 3


@pytest.mark.parametrize(("header", "seconds"), [({"Retry-After": "121"}, 121.0), ({}, None)])
def test_a_long_or_missing_retry_after_is_not_waited(server, isolated_downloads, header, seconds):
    server.route("GET", URL, Reply(429, b"", header))
    with pytest.raises(ss.RetryLater) as caught:
        ss.downloads.fetch(_url(b"x"), on_wait=lambda *a: pytest.fail("waited"))
    assert caught.value.seconds == seconds and isolated_downloads.slept == []
    assert isinstance(caught.value, ss.SourceMissingError)


def test_a_wait_can_be_cancelled(server):
    server.route("GET", URL, Reply(429, b"", {"Retry-After": "5"}))
    asked = []
    with pytest.raises(ss.DownloadCancelled):
        ss.downloads.fetch(_url(b"x"), cancelled=lambda: bool(asked.append(1)) or len(asked) > 3)
    assert len(_gets(server)) == 1


def test_progress_and_cancel_between_chunks(server, isolated_downloads):
    data = b"x" * 3_000_000
    url = _url(data)
    server.route("GET", URL, Reply(200, data))
    seen = []
    with pytest.raises(ss.DownloadCancelled):
        ss.downloads.fetch(url, progress=lambda *args: seen.append(args), cancelled=lambda: len(seen) >= 1)
    assert seen == [(URL, 1 << 20, len(data))]
    assert [p.suffix for p in isolated_downloads.folder.iterdir()] == [".lock"]
    seen.clear()
    ss.downloads.fetch(url, progress=lambda *args: seen.append(args))
    assert seen[-1] == (URL, len(data), len(data)) and len(seen) == 3
    seen.clear()
    ss.downloads.fetch(url, progress=lambda *args: seen.append(args))  # already here: once, complete
    assert seen == [(URL, len(data), len(data))]


# ---------------------------------------------------------------- spec.urls()


def test_spec_urls_list_each_file_once_with_its_size_and_host(tmp_path, server):
    data = b"x\n1\n2\n"
    local = tmp_path / "x.csv"
    local.write_bytes(data)
    url = _url(data, "https://Data.Example.org/x.csv")
    spec = ss.RecordingSpec("r", tables=[
        ss.Table("t", columns=[ss.Column("x", "double"), ss.Column("y", "double")],
                 parts=[ss.Part({"x": ss.Csv(url, "x"), "y": ss.Csv(url, "x")})]),
        ss.Table("u", columns=[ss.Column("z", "double")], parts=[ss.Part({"z": ss.Csv(local, "x")})])])
    [found] = spec.urls()
    assert found == url and found.host == "data.example.org" and found.size_bytes == len(data)
    assert ss.Csv(url, "x").urls() == [url] and ss.Csv(local, "x").urls() == []
    assert not found.downloaded()
    server.route("GET", url.url, Reply(200, data))
    ss.downloads.fetch(spec.urls())
    assert found.downloaded()


def test_a_url_array_is_signed_only_with_block_checks(tmp_path):
    data = b"x\n1\n2\n"
    (tmp_path / "x.csv").write_bytes(data)
    checked = ss.Csv(tmp_path / "x.csv", "x").checked()
    url = _url(data, "https://data.example.org/x.csv")

    def spec(array):
        return ss.RecordingSpec("r", tables=[ss.Table("t", columns=[ss.Column("x", "double")],
                                               parts=[ss.Part({"x": array}, row_count=2)])])

    with pytest.raises(ss.SpecError, match="block checks"):
        spec(ss.Csv(url, "x")).signing_digest()
    # With them, it is signed without downloading anything (the network is refused).
    assert len(spec(ss.Csv(url, "x", byte_range=checked.byte_range, check=checked.check)).signing_digest()) == 32
