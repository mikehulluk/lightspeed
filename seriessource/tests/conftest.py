import importlib
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest

from seriessource import _web, signin

downloads_module = importlib.import_module("seriessource.fetching")


@pytest.fixture
def ramp(tmp_path):
    """A .npy file of 200,000 float64 values: four blocks, the last short."""
    path = tmp_path / "ramp.npy"
    np.save(path, np.arange(200_000, dtype=np.float64))
    return path


class _RefuseNetwork(urllib.request.HTTPSHandler):
    def https_open(self, req):  # type: ignore[override]
        raise urllib.error.URLError(f"tests do not use the network ({req.full_url})")


class FakeKeyring:
    """A keychain in a dict, with the keyring backend's three calls."""

    def __init__(self):
        self.entries = {}

    def get_password(self, service, user):
        return self.entries.get((service, user))

    def set_password(self, service, user, password):
        self.entries[(service, user)] = password

    def delete_password(self, service, user):
        self.entries.pop((service, user), None)


@pytest.fixture(autouse=True)
def isolated_downloads(tmp_path, monkeypatch):
    """No test touches the network, the keychain, or the user's folders:
    downloads go to tmp_path/downloads, host decisions to
    tmp_path/config/seriessource/hosts.json, and waits are not slept but
    listed in the returned object's `slept`."""
    for name in ("https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY",
                 signin.TOKEN_ENV, signin.RESOURCE_ENV):
        monkeypatch.delenv(name, raising=False)
    folder = tmp_path / "downloads"
    monkeypatch.setenv("SERIESSOURCE_DOWNLOADS", str(folder))
    hosts = tmp_path / "config" / "seriessource" / "hosts.json"
    monkeypatch.setattr(downloads_module, "hosts_file", lambda: hosts)
    monkeypatch.setattr(downloads_module, "_mode", "auto")
    monkeypatch.setattr(downloads_module, "_confirmed", set())
    monkeypatch.setattr(_web, "https_handler_factory", _RefuseNetwork)
    slept = []
    monkeypatch.setattr(_web, "sleep", slept.append)
    monkeypatch.setattr(signin, "_store", signin.TokenStore(keyring_backend=None))
    return SimpleNamespace(folder=folder, hosts=hosts, slept=slept)


@pytest.fixture
def server(monkeypatch):
    """The local server (tests/localserver.py), answering for every https host."""
    from localserver import LocalHandler, LocalServer

    local = LocalServer()
    monkeypatch.setattr(_web, "https_handler_factory", lambda: LocalHandler(local.port))
    yield local
    local.close()
