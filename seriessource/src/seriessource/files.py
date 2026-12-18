"""The files a level-1 spec names (doc/seriessource.md, section 5.1)."""

from __future__ import annotations

import os
import pathlib
import re
from dataclasses import dataclass
from typing import Any, Union
from urllib.parse import urlsplit

from .errors import SpecError

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Path:
    """A file on this computer. Held as an absolute path: a relative one is
    taken from the current folder when the spec is made (section 16.1)."""

    path: str

    def __init__(self, path: str | os.PathLike[str]) -> None:
        if not isinstance(path, (str, os.PathLike)):
            raise SpecError(f"a path is a string or path, not {type(path).__name__}")
        text = os.fspath(path)
        if not isinstance(text, str) or not text:
            raise SpecError("a path names a file")
        object.__setattr__(self, "path", os.path.abspath(text))

    def __str__(self) -> str:
        return self.path


@dataclass(frozen=True)
class Url:
    """A file downloaded over https when needed, kept only if it is exactly
    these bytes."""

    url: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        if not isinstance(self.url, str) or not isinstance(self.sha256, str):
            raise SpecError("a URL file's url and sha256 are strings")
        parts = urlsplit(self.url)
        if parts.scheme != "https":
            raise SpecError(f"{self.url}: a URL must be https")
        if not parts.hostname:
            raise SpecError(f"{self.url}: a URL needs a host")
        if parts.username is not None or parts.password is not None:
            raise SpecError(f"{self.url}: a URL may not hold a user name or password")
        if not _SHA256.match(self.sha256):
            raise SpecError(f"{self.url}: sha256 must be 64 lower-case hex digits")
        if not isinstance(self.size_bytes, int) or isinstance(self.size_bytes, bool) or self.size_bytes < 0:
            raise SpecError(f"{self.url}: sizeBytes must be a whole number of bytes")

    def __str__(self) -> str:
        return self.url


@dataclass(frozen=True)
class SelfFile:
    """The file a spec is stored in, not yet known: a spec read on its own
    from inside a file keeps this until it is given that file."""

    def __str__(self) -> str:
        return "<the file holding this spec>"


SELF = SelfFile()

File = Union[Path, Url, SelfFile]


def as_file(file: File | str | os.PathLike[str]) -> File:
    if isinstance(file, (Path, Url, SelfFile)):
        return file
    if isinstance(file, (str, os.PathLike)):
        return Path(file)
    raise SpecError(f"a file is a path, ss.Path, ss.Url or ss.SELF, not {type(file).__name__}")


def _relative(path: str, base: str | os.PathLike[str] | None) -> str:
    if base is None:
        return pathlib.Path(path).as_posix()
    try:
        return pathlib.Path(os.path.relpath(path, os.path.abspath(os.fspath(base)))).as_posix()
    except ValueError:  # another drive
        return pathlib.Path(path).as_posix()


def file_to_json(
    file: File, *, base: str | os.PathLike[str] | None = None, self_path: str | os.PathLike[str] | None = None
) -> dict[str, Any]:
    """The JSON form. Paths are written relative to `base` (the folder the
    JSON goes in) where they can be; the file `self_path` is written as self."""
    if isinstance(file, SelfFile):
        return {"kind": "self"}
    if isinstance(file, Url):
        return {"kind": "url", "url": file.url, "sha256": file.sha256, "sizeBytes": file.size_bytes}
    if self_path is not None and os.path.abspath(os.fspath(self_path)) == file.path:
        return {"kind": "self"}
    return {"kind": "path", "path": _relative(file.path, base)}


def _field(obj: dict[str, Any], name: str, kind: type, where: str) -> Any:
    if name not in obj or obj[name] is None:
        raise SpecError(f"{where}: missing {name!r}")
    value = obj[name]
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise SpecError(f"{where}: {name!r} must be a {kind.__name__}")
    return value


_FIELDS = {"path": {"kind", "path"}, "url": {"kind", "url", "sha256", "sizeBytes"}, "self": {"kind"}}
_DRIVE = re.compile(r"^[A-Za-z]:[/\\]")


def file_from_json(
    obj: Any, *, base: str | os.PathLike[str] | None = None, self_path: str | os.PathLike[str] | None = None
) -> File:
    """Reads the JSON form. Relative paths are taken from `base` (default the
    current folder); `self` becomes `self_path` when it is known."""
    if not isinstance(obj, dict):
        raise SpecError("a file is a JSON object")
    kind = obj.get("kind")
    if kind in _FIELDS:
        unknown = sorted(set(obj) - _FIELDS[kind])
        if unknown:
            raise SpecError(f"a {kind} file has no field {', '.join(repr(name) for name in unknown)}")
    if kind == "path":
        path = _field(obj, "path", str, "file")
        if _DRIVE.match(path) and os.name != "nt":
            raise SpecError(f"{path} is a path on another computer's drive")
        if base is not None and not os.path.isabs(path):
            path = os.path.join(os.fspath(base), path)
        return Path(path)
    if kind == "url":
        return Url(_field(obj, "url", str, "file"), _field(obj, "sha256", str, "file"), _field(obj, "sizeBytes", int, "file"))
    if kind == "self":
        return Path(self_path) if self_path is not None else SELF
    raise SpecError(f"a file's kind is path, url or self, not {kind!r}")
