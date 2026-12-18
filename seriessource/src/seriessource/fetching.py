"""Downloading `url` files (doc/seriessource.md, sections 5.1 and 16.1).

A download goes to `<sha256>.part` under a lock on `<sha256>.lock`, so
processes downloading the same file at once download it once. It is not
resumed, and is renamed into place only when its size and digest match.
Redirects are followed only to https URLs on hosts downloads are allowed
from.
"""

from __future__ import annotations

import hashlib
import http.client
import os
import pathlib
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from filelock import FileLock, Timeout

from .errors import SourceChangedError, SourceMissingError, SpecError
from .files import Url

_CHUNK = 1 << 20
_UNSET: Any = object()

# How long to wait for another process downloading the same file.
_LOCK_SECONDS = 3600

# Downloads whose digest this process has confirmed, by their file state:
# a copy in the folder is trusted only once its bytes are seen to match.
_confirmed: set[tuple[str, int, int, int, int]] = set()


def _state(path: pathlib.Path) -> tuple[str, int, int, int, int] | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return (str(path), st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)


def _confirm(path: pathlib.Path, url: Url) -> bool:
    """Whether the downloaded copy is exactly the declared bytes; hashed once
    per process while the file is unchanged."""
    state = _state(path)
    if state is None or state[1] != url.size_bytes:
        return False
    if state in _confirmed:
        return True
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    if digest.hexdigest() != url.sha256 or _state(path) != state:
        return False
    _confirmed.add(state)
    return True


def _default_folder() -> pathlib.Path:
    env = os.environ.get("SERIESSOURCE_DOWNLOADS")
    if env:
        return pathlib.Path(env)
    if sys.platform == "win32":
        root = pathlib.Path(os.environ.get("LOCALAPPDATA", pathlib.Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        root = pathlib.Path.home() / "Library" / "Caches"
    else:
        root = pathlib.Path(os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache"))
    return root / "seriessource" / "downloads"


def _host_refusal(url: str) -> str | None:
    """Why `url` may not be downloaded from, or None."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https":
        return f"{url} is not https"
    host = (parts.hostname or "").lower()
    if host in _settings.block:
        return f"downloads from {host} are blocked"
    if _settings.allow is not None and host not in _settings.allow:
        return f"{host} is not among the hosts downloads are allowed from"
    return None


class _CheckedRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        refusal = _host_refusal(newurl)
        if refusal is not None:
            raise SourceMissingError(f"{req.full_url} redirects to {newurl}: {refusal}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _urlopen(url: str) -> Any:
    return urllib.request.build_opener(_CheckedRedirects()).open(url, timeout=60)


@dataclass
class _Settings:
    mode: str = "auto"
    allow: tuple[str, ...] | None = None
    block: tuple[str, ...] = ()
    folder: pathlib.Path | None = None
    # How a URL is opened, replaceable in tests.
    opener: Callable[[str], Any] = _urlopen


_settings = _Settings()


def downloads(
    mode: str | None = None,
    *,
    allow: Iterable[str] | None = _UNSET,
    block: Iterable[str] = _UNSET,
    folder: str | os.PathLike[str] | None = _UNSET,
) -> None:
    """Sets how `url` files are fetched, for the whole process (not safe to
    call while another thread is downloading). Each argument left out is
    unchanged.

    `mode`: "auto" (download when opened, the default) or "never" (raise
    SourceMissingError). `allow`: the only hosts downloaded from, or None for
    any (the default). `block`: hosts never downloaded from. `folder`: where
    downloads are kept, or None for $SERIESSOURCE_DOWNLOADS, else the user's
    cache folder."""
    if mode is not None:
        if mode not in ("auto", "never"):
            raise SpecError(f"downloads mode is 'auto' or 'never', not {mode!r}")
        _settings.mode = mode
    if allow is not _UNSET:
        _settings.allow = None if allow is None else tuple(host.lower() for host in allow)
    if block is not _UNSET:
        _settings.block = tuple(host.lower() for host in block)
    if folder is not _UNSET:
        _settings.folder = None if folder is None else pathlib.Path(folder)


def download_folder() -> pathlib.Path:
    return _settings.folder if _settings.folder is not None else _default_folder()


def local_copy(url: Url) -> pathlib.Path:
    """The downloaded file, downloading it first if needed and allowed."""
    folder = download_folder()
    final = folder / url.sha256
    try:
        if _confirm(final, url):
            return final
    except OSError as error:
        raise SourceMissingError(f"{final}, the download of {url.url}, cannot be read: {error}") from error
    if _settings.mode == "never":
        raise SourceMissingError(f"{url.url} is not downloaded, and downloads are off")
    refusal = _host_refusal(url.url)
    if refusal is not None:
        raise SourceMissingError(f"{url.url}: {refusal}")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        lock = FileLock(str(folder / f"{url.sha256}.lock"), timeout=_LOCK_SECONDS)
        lock.acquire()
    except Timeout as error:
        raise SourceMissingError(f"{url.url}: another process has been downloading it for over "
                                 f"{_LOCK_SECONDS} s") from error
    except OSError as error:
        raise SourceMissingError(f"{url.url} cannot be downloaded into {folder}: {error}") from error
    try:
        if _confirm(final, url):
            return final
        part = folder / f"{url.sha256}.part"
        digest = hashlib.sha256()
        size = 0
        try:
            with _settings.opener(url.url) as response, open(part, "wb") as out:
                while True:
                    chunk = response.read(_CHUNK)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > url.size_bytes:
                        raise SourceChangedError(f"{url.url} is larger than the {url.size_bytes} bytes declared")
                    digest.update(chunk)
                    out.write(chunk)
            if size != url.size_bytes:
                raise SourceChangedError(f"{url.url} gave {size} bytes, not the {url.size_bytes} declared")
            if digest.hexdigest() != url.sha256:
                raise SourceChangedError(f"{url.url} does not have the declared sha256")
            os.replace(part, final)
            state = _state(final)
            if state is not None:
                _confirmed.add(state)
        except (OSError, http.client.HTTPException) as error:
            part.unlink(missing_ok=True)
            if isinstance(error, SourceMissingError):
                raise
            raise SourceMissingError(f"{url.url} could not be downloaded: {error}") from error
        except BaseException:
            part.unlink(missing_ok=True)
            raise
    finally:
        lock.release()  # the .lock file is left: removing it would race with a waiting process
    return final
