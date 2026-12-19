from __future__ import annotations

from pathlib import Path

import pytest
import seriessource as ss

from lightspeed.cachefolder import resolve_cache_folder


@pytest.fixture(autouse=True)
def _clear_cache_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LIGHTSPEED_CACHE_FOLDER", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)


def test_explicit_arg_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIGHTSPEED_CACHE_FOLDER", str(tmp_path / "env-dir"))
    explicit = tmp_path / "explicit-dir"

    result = resolve_cache_folder(explicit)

    assert result == explicit.resolve()
    assert result.is_dir()


def test_env_var_wins_over_the_users_cache_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_dir = tmp_path / "env-dir"
    monkeypatch.setenv("LIGHTSPEED_CACHE_FOLDER", str(env_dir))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))

    result = resolve_cache_folder()

    assert result == env_dir.resolve()
    assert result.is_dir()


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
def test_the_users_cache_folder_is_seriessources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    monkeypatch.setattr("seriessource.fetching.sys.platform", platform)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    root = {"linux": tmp_path / "xdg-cache", "darwin": tmp_path / "home" / "Library" / "Caches",
            "win32": tmp_path / "local-app-data"}[platform]

    assert ss.user_cache_folder() == root
    assert resolve_cache_folder() == (root / "lightspeed").resolve()
    monkeypatch.delenv("SERIESSOURCE_DOWNLOADS", raising=False)
    assert ss.downloads.folder() == root / "seriessource" / "downloads"


def test_home_fallback_when_nothing_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("seriessource.fetching.sys.platform", "linux")
    assert ss.user_cache_folder() == Path.home() / ".cache"
