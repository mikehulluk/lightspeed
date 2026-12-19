"""Downloading `url` files (doc/seriessource.md, section 5.5).

- **One folder**, shared by every tool on the computer: `<sha256>`, with
  `<sha256>.part` and `<sha256>.lock` while one is in progress, so processes
  fetching the same file at once fetch it once.
- **Trust.** A download is kept only if it is exactly the declared size and
  SHA-256, hashed as it arrives; a kept copy is then trusted by its size (its
  blocks are checked as read), and hashed whole once per process for an
  array without block checks.
- **Hosts** are allowed, blocked or undecided, in the user's config folder
  (`seriessource/hosts.json`); a blocked host is never contacted.
- **Modes**: reading fetches from allowed or undecided hosts ("auto"), only
  from allowed hosts ("allowed"), or never ("never"). `fetch` fetches on
  purpose, from any host that is not blocked.
- **Sign-in** is `signin`'s: a 401 raises `NeedsSignIn(url, plan)`.
"""

from __future__ import annotations

import email.utils
import hashlib
import http.client
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Iterable

from filelock import FileLock, Timeout

from . import _web, signin
from ._web import TIMEOUT_SECONDS, USER_AGENT, build_opener, host_of, is_https, normalize_host
from .jsontext import read_json
from .errors import (
    JsonError,
    DownloadCancelled,
    DownloadRefused,
    Error,
    NeedsSignIn,
    NoAccess,
    NotDownloaded,
    RetryLater,
    SourceChangedError,
    SourceMissingError,
    SpecError,
    format_size,
)
from .files import Url, write_json_atomic
from .hashing import is_sha256

MODES = ("auto", "allowed", "never")
MAX_TRIES = 3
MAX_RETRY_AFTER_SECONDS = 120
_CHUNK = 1 << 20
# How long to wait for another process downloading the same file.
_LOCK_SECONDS = 3600

_mode = "auto"

# Downloads this process has hashed whole, by their file state.
_confirmed: set[tuple[str, int, int, int, int]] = set()


# ---------------------------------------------------------------- folders


def user_cache_folder() -> pathlib.Path:
    """The user's cache folder, where seriessource's downloads and
    lightspeed's pyramids go by default: `%LOCALAPPDATA%` on Windows
    (`~/AppData/Local` without it), `~/Library/Caches` on macOS, and
    `$XDG_CACHE_HOME` (`~/.cache` without it) elsewhere."""
    if sys.platform == "win32":
        return pathlib.Path(os.environ.get("LOCALAPPDATA") or pathlib.Path.home() / "AppData" / "Local")
    if sys.platform == "darwin":
        return pathlib.Path.home() / "Library" / "Caches"
    return pathlib.Path(os.environ.get("XDG_CACHE_HOME") or pathlib.Path.home() / ".cache")


def download_folder() -> pathlib.Path:
    """Where downloaded files are kept, by their SHA-256:
    `$SERIESSOURCE_DOWNLOADS`, else `user_cache_folder()/seriessource/downloads`."""
    env = os.environ.get("SERIESSOURCE_DOWNLOADS")
    if env:
        return pathlib.Path(env)
    return user_cache_folder() / "seriessource" / "downloads"


def hosts_file() -> pathlib.Path:
    """The user's config folder's `seriessource/hosts.json`."""
    if sys.platform == "win32":
        root = pathlib.Path(os.environ.get("APPDATA") or pathlib.Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        root = pathlib.Path.home() / "Library" / "Application Support"
    else:
        root = pathlib.Path(os.environ.get("XDG_CONFIG_HOME") or pathlib.Path.home() / ".config")
    return root / "seriessource" / "hosts.json"


# ---------------------------------------------------------------- hosts and modes


def _read_hosts() -> dict[str, list[str]]:
    """{"allowed": [...], "blocked": [...]}, as the file holds them."""
    path = hosts_file()
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return {"allowed": [], "blocked": []}
    except OSError as error:
        raise Error(f"{path} cannot be read: {error}") from error
    try:
        obj = read_json(data, str(path))
    except JsonError:
        obj = None
    if (not isinstance(obj, dict) or set(obj) - {"allowed", "blocked"}
            or not all(isinstance(v, list) and all(isinstance(h, str) and normalize_host(h) == h for h in v)
                       for v in obj.values())):
        raise Error(f"{path} is not a hosts file: it is {{\"allowed\": [host, ...], \"blocked\": [host, ...]}}, "
                    "each host in lower case (punycode for a non-ASCII name); change it with ss.downloads.decide")
    return {"allowed": obj.get("allowed", []), "blocked": obj.get("blocked", [])}


def _decision(host: str) -> str | None:
    hosts = _read_hosts()
    if host in hosts["blocked"]:
        return "block"
    if host in hosts["allowed"]:
        return "allow"
    return None


class Downloads:
    """`ss.downloads`: the one way to reach downloads. The process's `mode`,
    the user's host decisions (`decide`, `decisions`), fetching on purpose
    (`fetch`), the download `folder` and emptying it (`delete_all`), and
    `MAX_TRIES`."""

    MAX_TRIES = MAX_TRIES

    def mode(self, mode: str | None = None) -> str:
        """Sets the mode for the process, if given; returns it. "auto" (the
        default) fetches a `url` file from an allowed or undecided host when
        it is opened, "allowed" only from an allowed host, and "never"
        fetches nothing while reading, raising `NotDownloaded`."""
        global _mode
        if mode is not None:
            if mode not in MODES:
                raise ValueError(f"the downloads mode is one of {', '.join(map(repr, MODES))}, not {mode!r}")
            _mode = mode
        return _mode

    def decide(self, host: str, decision: str | None) -> None:
        """Remembers "allow" or "block" for exactly `host` (a host, or a URL
        to take it from), for every tool of this user; None forgets it."""
        if decision not in ("allow", "block", None):
            raise ValueError(f"a host decision is 'allow', 'block' or None, not {decision!r}")
        exact = normalize_host(host) if isinstance(host, str) else None
        if exact is None:
            raise ValueError(f"{host!r} is not a host")
        hosts = _read_hosts()
        for key in ("allowed", "blocked"):
            hosts[key] = [h for h in hosts[key] if h != exact]
        if decision is not None:
            hosts["allowed" if decision == "allow" else "blocked"].append(exact)
        path = hosts_file()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(str(path), {key: sorted(value) for key, value in hosts.items()})
        except OSError as error:
            raise Error(f"{path} cannot be written: {error}") from error

    def decisions(self) -> dict[str, str]:
        """Every decided host, "allow" or "block"; a host in both lists is
        blocked."""
        hosts = _read_hosts()
        found = {host: "allow" for host in hosts["allowed"]}
        found.update({host: "block" for host in hosts["blocked"]})
        return dict(sorted(found.items()))

    def fetch(self, urls: Url | Iterable[Url], *, progress: Callable[[str, int, int], None] | None = None,
              cancelled: Callable[[], bool] | None = None,
              on_wait: Callable[[str, float, int], None] | None = None) -> list[pathlib.Path]:
        return fetch(urls, progress=progress, cancelled=cancelled, on_wait=on_wait)

    def folder(self) -> pathlib.Path:
        return download_folder()

    def delete_all(self) -> int:
        return delete_downloads()


downloads = Downloads()


# ---------------------------------------------------------------- the folder


def _state(path: pathlib.Path) -> tuple[str, int, int, int, int] | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return (str(path), st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)


def _trusted(url: Url, whole: bool) -> pathlib.Path | None:
    """The kept copy, if it is the declared size and, when `whole`, hashed
    whole (once per process) to the declared SHA-256; else None."""
    path = download_folder() / url.sha256
    try:
        state = _state(path)
        if state is None or state[1] != url.size_bytes:
            return None
        if not whole or state in _confirmed:
            return path
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(_CHUNK), b""):
                digest.update(chunk)
        if digest.hexdigest() != url.sha256 or _state(path) != state:
            return None
    except OSError as error:
        raise SourceMissingError(f"{path}, the download of {url.url}, cannot be read: {error}") from error
    _confirmed.add(state)
    return path


def is_downloaded(url: Url) -> bool:
    """Whether `url` is in the download folder (trusted by its size)."""
    return _trusted(url, whole=False) is not None


def delete_downloads() -> int:
    """Empties the download folder of what seriessource put there, but for
    downloads in progress; how many files went. The empty `.lock` files
    stay: removing one could let two processes hold its lock."""
    folder = download_folder()
    try:
        names = {entry.name for entry in folder.iterdir()}
    except FileNotFoundError:
        return 0
    except OSError as error:
        raise SourceMissingError(f"{folder} cannot be read: {error}") from error
    removed = 0
    for sha in sorted({name.split(".")[0] for name in names if is_sha256(name.split(".")[0])}):
        files = [name for name in (sha, f"{sha}.part") if name in names]
        if not files:
            continue
        lock = FileLock(str(folder / f"{sha}.lock"))
        try:
            lock.acquire(timeout=0)
        except Timeout:
            continue  # being downloaded
        try:
            for name in files:
                (folder / name).unlink(missing_ok=True)
                removed += 1
        finally:
            lock.release()
    return removed


# ---------------------------------------------------------------- reading and fetching


def local_copy(url: Url, *, whole: bool) -> pathlib.Path:
    """The downloaded file for an array being opened, fetched first if the
    mode allows. `whole`: the array has no block checks, so the copy is
    hashed whole before use."""
    final = _trusted(url, whole)
    if final is not None:
        return final
    host = host_of(url.url)
    if _mode == "never":
        raise NotDownloaded(url.url, url.size_bytes, host)
    decision = _decision(host)
    if _mode == "allowed" and decision != "allow":
        reason = "blocked" if decision == "block" else "undecided"
        raise DownloadRefused(url.url, reason, f"{url.url}: {host} is {reason}, and only allowed hosts are fetched "
                              f"from while reading (ss.downloads.mode(\"allowed\")); ss.downloads.fetch() it, or "
                              f"ss.downloads.decide({host!r}, \"allow\")")
    return _get(url, whole, None, None, None)


def fetch(urls: Url | Iterable[Url], *, progress: Callable[[str, int, int], None] | None = None,
          cancelled: Callable[[], bool] | None = None,
          on_wait: Callable[[str, float, int], None] | None = None) -> list[pathlib.Path]:
    """Downloads each `url` file not already downloaded, in this thread, from
    any host that is not blocked, whatever the mode; returns where each is.

    `progress(url, done, total)` as bytes arrive (once, done == total, for a
    file already here); `cancelled()` is polled between 1 MB chunks and
    while waiting; `on_wait(url, seconds, attempt)` before waiting out a 429
    or 503 with `Retry-After` (at most 120 s each, 3 tries)."""
    urls = [urls] if isinstance(urls, Url) else list(urls)
    for url in urls:
        if not isinstance(url, Url):
            raise SpecError(f"ss.downloads.fetch takes ss.Url files (spec.urls()), not {type(url).__name__}")
    paths = []
    for url in urls:
        final = _trusted(url, whole=False)
        if final is None:
            final = _get(url, False, progress, cancelled, on_wait)
        elif progress is not None:
            progress(url.url, url.size_bytes, url.size_bytes)
        paths.append(final)
    return paths


def _refuse_blocked(original: str, url: str) -> None:
    host = host_of(url)
    if _decision(host) == "block":
        via = "" if url == original else f" (redirected to {url})"
        raise DownloadRefused(original, "blocked", f"{original}{via}: downloads from {host} are blocked; "
                              f"ss.downloads.decide({host!r}, None) forgets that")


def _get(url: Url, whole: bool, progress: Any, cancelled: Any, on_wait: Any) -> pathlib.Path:
    """Downloads `url` under its lock, unless another process just did."""
    _refuse_blocked(url.url, url.url)
    folder = download_folder()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        lock = FileLock(str(folder / f"{url.sha256}.lock"))
        deadline = time.monotonic() + _LOCK_SECONDS
        while True:
            try:
                lock.acquire(timeout=0.25)
                break
            except Timeout:
                if cancelled is not None and cancelled():
                    raise DownloadCancelled(f"The download of {url.url} was cancelled") from None
                if time.monotonic() > deadline:
                    raise SourceMissingError(f"{url.url}: another process has been downloading it for over "
                                             f"{_LOCK_SECONDS} s") from None
    except Error:
        raise
    except OSError as error:
        raise SourceMissingError(f"{url.url} cannot be downloaded into {folder}: {error}") from error
    try:
        final = _trusted(url, whole)
        if final is not None:
            return final
        return _download(url, folder, progress, cancelled, on_wait)
    finally:
        lock.release()  # the .lock file stays: removing it would race with a waiting process


def _download(url: Url, folder: pathlib.Path, progress: Any, cancelled: Any, on_wait: Any) -> pathlib.Path:
    """With the token for its resource, renewed once on `invalid_token`, and
    a 429 or 503's `Retry-After` waited out."""
    tokens = signin.store()
    token = tokens.ready(tokens.token_for(url.url))
    renewed = False
    attempt = 0
    while True:
        attempt += 1
        try:
            return _attempt(url, folder, token, progress, cancelled)
        except _Challenged as challenged:
            if (not renewed and not challenged.insufficient_scope and token is not None and token.refresh_token
                    and challenged.challenge.error == "invalid_token" and attempt < MAX_TRIES):
                renewed = True
                token.access_token = None
                token = tokens.ready(token)
                if token is not None:
                    continue
            raise _needs_sign_in(url.url, challenged) from None
        except _Busy as busy:
            if busy.seconds is None or busy.seconds > MAX_RETRY_AFTER_SECONDS or attempt >= MAX_TRIES:
                when = "later" if busy.seconds is None else f"in {busy.seconds:g} s"
                raise RetryLater(url.url, busy.seconds, f"{host_of(url.url)} is busy (HTTP {busy.status}); "
                                 f"try again {when} ({url.url})") from None
            if on_wait is not None:
                on_wait(url.url, busy.seconds, attempt)
            if _web.wait(busy.seconds, cancelled):
                raise DownloadCancelled(f"The download of {url.url} was cancelled") from None


def _needs_sign_in(url: str, challenged: "_Challenged") -> NeedsSignIn:
    host = host_of(url)
    more = " with more access" if challenged.insufficient_scope else ""
    if not signin.installed():
        return NeedsSignIn(url, None, f"{host} needs a sign-in{more} to give you {url}: install "
                           "seriessource[signin] to sign in, or give a token in $SERIESSOURCE_BEARER_TOKEN "
                           "for $SERIESSOURCE_BEARER_RESOURCE")
    plan = signin.discover(url, challenged.challenge)
    return NeedsSignIn(url, plan, f"{host} needs you to sign in{more} to give you {url}: "
                       "ss.signin.start(error.plan), then ss.signin.poll")


class _Challenged(Exception):
    def __init__(self, challenge: signin.Challenge, insufficient_scope: bool) -> None:
        self.challenge, self.insufficient_scope = challenge, insufficient_scope


class _Busy(Exception):
    def __init__(self, status: int, seconds: float | None) -> None:
        self.status, self.seconds = status, seconds


def parse_retry_after(value: str | None) -> float | None:
    """Retry-After as seconds from now: delay-seconds or an HTTP date."""
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(int(value))
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    return max(0.0, when.timestamp() - time.time())


class _Redirects(urllib.request.HTTPRedirectHandler):
    """Follows https redirects to hosts that are not blocked; puts the token
    back only where its resource covers the new URL (it is sent as an
    unredirected header, so it is dropped on every redirect)."""

    def __init__(self, original: str, token: signin.Token | None) -> None:
        super().__init__()
        self.original, self.token = original, token

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        if not is_https(newurl):
            raise DownloadRefused(self.original, "not https", f"{req.full_url} redirects to {newurl}, which is not "
                                  "https (or holds a user name or password); seriessource does not follow that")
        _refuse_blocked(self.original, newurl)
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and self.token is not None and signin.resource_covers(self.token.resource, newurl):
            new.add_unredirected_header("Authorization", f"Bearer {self.token.access_token}")
        return new


def _outcome(url: str, error: urllib.error.HTTPError, token: signin.Token | None) -> Exception:
    """What an error answer means."""
    status, headers = error.code, error.headers
    failed = error.geturl() or url
    error.close()
    host = host_of(url)
    redirected = failed != url
    challenge = signin.parse_bearer_challenge(headers.get_all("WWW-Authenticate") or []) if headers else None
    who = (f"your account {token.account}" if token is not None and token.account
           else "your account" if token is not None else "you")
    if status == 401:
        if redirected:
            return NoAccess(url, status, f"{url} sent seriessource on to {host_of(failed)}, which refused it "
                            "(HTTP 401); seriessource does not sign in to a site it was redirected to")
        if challenge is None:
            return NoAccess(url, status, f"{host} asks for a sign-in seriessource cannot do ({url}, HTTP 401)")
        return _Challenged(challenge, insufficient_scope=False)
    if status == 403 and not redirected and challenge is not None and challenge.error == "insufficient_scope":
        return _Challenged(challenge, insufficient_scope=True)
    if status in (403, 404):
        return NoAccess(url, status, f"{host} does not let {who} read {url} (HTTP {status})")
    if status == 409:
        return SourceChangedError(f"{url} has changed on {host} since the spec was made (HTTP 409)")
    if status in (429, 503):
        return _Busy(status, parse_retry_after(headers.get("Retry-After") if headers else None))
    return SourceMissingError(f"Could not download {url}: HTTP {status}")


def _reason(error: BaseException) -> str:
    reason = getattr(error, "reason", None)
    return str(reason if reason is not None else error)


def _attempt(url: Url, folder: pathlib.Path, token: signin.Token | None, progress: Any,
             cancelled: Any) -> pathlib.Path:
    """One request: the bytes into `<sha256>.part`, hashed as they arrive,
    renamed to `<sha256>` only if they are the declared size and SHA-256."""
    if token is not None and not (token.access_token and signin.resource_covers(token.resource, url.url)):
        token = None
    request = urllib.request.Request(url.url, headers={"User-Agent": USER_AGENT})
    if token is not None:
        request.add_unredirected_header("Authorization", f"Bearer {token.access_token}")
    final, part = folder / url.sha256, folder / f"{url.sha256}.part"
    digest = hashlib.sha256()
    done = 0
    try:
        try:
            response = build_opener(_Redirects(url.url, token)).open(request, timeout=TIMEOUT_SECONDS)
        except urllib.error.HTTPError as error:
            raise _outcome(url.url, error, token) from None
        except Error:
            raise
        except (OSError, http.client.HTTPException) as error:
            raise SourceMissingError(f"Could not download {url.url}: {_reason(error)}") from None
        with response, open(part, "wb") as out:
            while True:
                if cancelled is not None and cancelled():
                    raise DownloadCancelled(f"The download of {url.url} was cancelled")
                try:
                    chunk = response.read(_CHUNK)
                except (OSError, http.client.HTTPException) as error:
                    raise SourceMissingError(f"Could not download {url.url}: {_reason(error)}") from None
                if not chunk:
                    if getattr(response, "length", None):  # bytes the answer promised that never came
                        raise SourceMissingError(f"Could not download {url.url}: the connection closed "
                                                 f"after {done} bytes")
                    break
                done += len(chunk)
                if done > url.size_bytes:
                    raise SourceChangedError(f"{url.url} is larger than the {format_size(url.size_bytes)} declared")
                digest.update(chunk)
                out.write(chunk)
                if progress is not None:
                    progress(url.url, done, url.size_bytes)
        if done != url.size_bytes:
            raise SourceChangedError(f"{url.url} gave {done} bytes, not the {url.size_bytes} declared")
        if digest.hexdigest() != url.sha256:
            raise SourceChangedError(f"{url.url} does not have the declared sha256")
        os.replace(part, final)
    except Error:
        raise
    except OSError as error:
        raise SourceMissingError(f"{url.url} cannot be downloaded into {folder}: {error}") from error
    finally:
        part.unlink(missing_ok=True)
    state = _state(final)
    if state is not None:
        _confirmed.add(state)
    return final


Downloads.fetch.__doc__ = fetch.__doc__
Downloads.folder.__doc__ = download_folder.__doc__
Downloads.delete_all.__doc__ = delete_downloads.__doc__
