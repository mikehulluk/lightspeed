"""Every error seriessource raises (doc/seriessource.md, section 4.2)."""

from __future__ import annotations

import re
from typing import Any


class Error(Exception):
    """Base of every seriessource error. `array` is the level-1 spec
    (`ArraySpec`) whose opening or reading raised it, when a recording's
    column was being read (`ColumnSource`); None otherwise."""

    array: Any = None


class SpecError(Error, ValueError):
    """The spec is malformed or inconsistent."""


class JsonError(SpecError):
    """`ss.read_json` refused a document's text. `where` is what was read (a
    file, say), `place` the place in the document (`tables[0].name`, or ""
    for the text as a whole) and `reason` what is wrong there."""

    def __init__(self, where: str, place: str, reason: str) -> None:
        self.where, self.place, self.reason = where, place, reason
        super().__init__(f"{where}: {place}: {reason}" if place else f"{where} {reason}")


class SourceMissingError(Error, FileNotFoundError):
    """A file is not there, or a remote file is not downloaded."""


class SourceChangedError(Error):
    """A file is not what the spec says. `block` is the number of the block
    whose check failed, when one did."""

    block: int | None = None


class SourceRewrittenError(SourceChangedError):
    """A template's promise about how its files change was broken."""


class RowsLostError(Error):
    """Rows a follower had not reached were dropped."""


class FollowerConflictError(Error):
    """A follower's state was changed by another process."""


# -- downloads (section 5.5): each a SourceMissingError but wrong bytes,
# which are a SourceChangedError.


def format_size(size_bytes: int) -> str:
    """A size as people say it: 999 bytes, 1.5 MB (which `parse_size` reads back)."""
    if size_bytes < 1000:
        return f"{size_bytes} bytes"
    size = float(size_bytes)
    for unit in ("KB", "MB", "GB", "TB"):
        size /= 1000
        if size < 1000:
            break
    return f"{size:.1f} {unit}"


_SIZE_UNITS = {"": 1, "b": 1, "byte": 1, "bytes": 1, "kb": 10**3, "mb": 10**6, "gb": 10**9, "tb": 10**12,
               "kib": 2**10, "mib": 2**20, "gib": 2**30, "tib": 2**40}
_SIZE = re.compile(r"\s*(\d+(?:\.\d*)?|\.\d+)\s*([A-Za-z]*)\s*")


def parse_size(text: str) -> int:
    """A size as people write it, in bytes: "4 GB", "100GB", "1.5 MB",
    "512 KiB", "999 bytes", "1000". KB, MB, GB and TB are powers of 1000, as
    `format_size` writes them; KiB, MiB, GiB and TiB powers of 1024. Units
    are read in any case; a fraction of a byte is rounded. ValueError for
    anything else."""
    if not isinstance(text, str):
        raise TypeError(f"parse_size takes text such as '4 GB', not {type(text).__name__}")
    found = _SIZE.fullmatch(text)
    unit = _SIZE_UNITS.get(found.group(2).lower()) if found else None
    if unit is None:
        raise ValueError(f"{text!r} is not a size: write a number and a unit, such as '4 GB', '512 MiB' or "
                         "'1000 bytes'")
    return round(float(found.group(1)) * unit)


class NotDownloaded(SourceMissingError):
    """A `url` file is not downloaded, and reading may not fetch it
    (`ss.downloads.mode("never")`): `ss.downloads.fetch` it."""

    def __init__(self, url: str, size_bytes: int, host: str) -> None:
        super().__init__(f"{url} ({format_size(size_bytes)} from {host}) is not downloaded: "
                         "ss.downloads.fetch() it, or read with ss.downloads.mode(\"auto\")")
        self.url, self.size_bytes, self.host = url, size_bytes, host


class DownloadRefused(SourceMissingError):
    """A host may not be downloaded from. `reason` is "blocked" (the host is
    blocked), "undecided" (`ss.downloads.mode("allowed")` and the host is not
    allowed) or "not https" (a redirect off https)."""

    def __init__(self, url: str, reason: str, text: str) -> None:
        super().__init__(text)
        self.url, self.reason = url, reason


class NeedsSignIn(SourceMissingError):
    """The file's own origin wants a sign-in. `plan` is where and how to sign
    in (`ss.signin.start(plan)`), or None when `seriessource[signin]` is not
    installed."""

    def __init__(self, url: str, plan: object | None, text: str) -> None:
        super().__init__(text)
        self.url, self.plan = url, plan


class NoAccess(SourceMissingError):
    """The host does not let this account (or no account) read the file:
    403 or 404, or a 401 that cannot be signed in to."""

    def __init__(self, url: str, status: int, text: str) -> None:
        super().__init__(text)
        self.url, self.status = url, status


class RetryLater(SourceMissingError):
    """The host is busy (429 or 503): `seconds` is its Retry-After, or None
    if it gave none."""

    def __init__(self, url: str, seconds: float | None, text: str) -> None:
        super().__init__(text)
        self.url, self.seconds = url, seconds


class DownloadCancelled(SourceMissingError):
    """`cancelled()` said so."""


class SignInError(SourceMissingError):
    """Signing in did not work; the text is for the reader."""


class SignInRefused(SignInError):
    """The site broke one of the sign-in rules, so seriessource will not sign
    in to it."""


class SignInDenied(SignInError):
    pass


class SignInExpired(SignInError):
    pass


class SignInCancelled(SignInError):
    pass
