"""The files a level-1 spec names (doc/seriessource.md, section 5.1)."""

from __future__ import annotations

import json
import os
import pathlib
import re
import secrets
from dataclasses import dataclass
from typing import Any, Union
from urllib.parse import urlsplit

from ._web import host_of
from .errors import SpecError
from .hashing import is_sha256
from .jsontext import _expect_object, _required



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
        if not is_sha256(self.sha256):
            raise SpecError(f"{self.url}: sha256 must be 64 lower-case hex digits")
        if not isinstance(self.size_bytes, int) or isinstance(self.size_bytes, bool) or self.size_bytes < 0:
            raise SpecError(f"{self.url}: sizeBytes must be a whole number of bytes")

    def __str__(self) -> str:
        return self.url

    @property
    def host(self) -> str:
        """Its host, as host decisions name it: lower case, punycode for a
        non-ASCII name."""
        return host_of(self.url)

    def downloaded(self) -> bool:
        """Whether it is in the download folder (section 5.5)."""
        from .fetching import is_downloaded

        return is_downloaded(self)

    @classmethod
    def of_file(cls, url: str, path: str | os.PathLike[str]) -> "Url":
        """The `Url` of a local file published at `url`: its `sha256` and
        `size_bytes` worked out from the file, read once."""
        import hashlib

        digest = hashlib.sha256()
        size = 0
        try:
            with open(path, "rb") as handle:
                while chunk := handle.read(1 << 20):
                    digest.update(chunk)
                    size += len(chunk)
        except OSError as error:
            from .arrays import _os_error

            raise _os_error(os.fspath(path), error, "read") from error
        return cls(url, digest.hexdigest(), size)


@dataclass(frozen=True)
class SelfFile:
    """The file a spec is stored in, not yet known: a spec read on its own
    from inside a file keeps this until it is given that file."""

    def __str__(self) -> str:
        return "<the file holding this spec>"


SELF = SelfFile()

# The extension each kind of document is saved with, so a tool can tell
# them apart before opening one (section 4.3). JSON inside.
EXTENSIONS = {"recording": ".ssrec", "template": ".sstemplate", "followerState": ".ssfollow"}


def document_kind(path: str) -> str:
    """The kind of document a path's extension names, or SpecError."""
    ext = os.path.splitext(path)[1]
    for kind, known in EXTENSIONS.items():
        if ext == known:
            return kind
    raise SpecError(f"{path} is not a seriessource document: their names end in "
                    + ", ".join(f"{e} ({k})" for k, e in EXTENSIONS.items()))


def require_extension(path: str, kind: str, what: str) -> None:
    if os.path.splitext(path)[1] != EXTENSIONS[kind]:
        raise SpecError(f"{what} is saved with a name ending in {EXTENSIONS[kind]}, not {os.path.basename(path)!r}")


def create_temporary(folder: str, name: str) -> tuple[int, str]:
    """A new file in `folder` named after `name` (hidden, ending `.part`),
    opened for writing: (descriptor, path). Made as `open()` makes a file,
    so its permissions are 0o666 less the umask, not 0o600."""
    while True:
        temporary = os.path.join(folder, f".{name}.{secrets.token_hex(6)}.part")
        try:
            return os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o666), temporary
        except FileExistsError:
            continue


def refuse_existing(path: str, overwrite: bool) -> None:
    """A FileExistsError for something already at `path`, unless
    `overwrite` (which must be True or False)."""
    if not isinstance(overwrite, bool):
        raise TypeError(f"overwrite is True or False, not {overwrite!r}")
    if not overwrite and os.path.lexists(path):
        raise FileExistsError(f"{path} already exists; pass overwrite=True to replace it")


def write_json_atomic(path: str, obj: Any) -> None:
    """Writes `obj` as JSON to `path` in one step: to a temporary file in the
    same folder, flushed to disk, then renamed over `path`. The file gets
    the permissions `open()` would give it (0o666 less the umask)."""
    folder = os.path.dirname(path)
    handle, temporary = create_temporary(folder, os.path.basename(path))
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


_PATTERN = re.compile(r"^(\{file\}|\{dir\}/)")


@dataclass(frozen=True)
class FilePattern:
    """A file named after a template's matched file (section 8): `{file}` its
    absolute path, `{dir}` its folder, `{stem}` its name without its last
    extension. It begins with `{file}` or `{dir}/`. Only templates hold
    patterns; `scan` fills them in."""

    pattern: str

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, str) or not _PATTERN.match(self.pattern):
            raise SpecError(f"a file pattern begins with {{file}} or {{dir}}/, not {self.pattern!r}")
        rest = re.sub(r"\{(file|dir|stem)\}", "", self.pattern)
        if "{" in rest or "}" in rest:
            raise SpecError(f"a file pattern holds {{file}}, {{dir}} and {{stem}}, and no other braces: "
                            f"{self.pattern!r}")

    def fill(self, matched: str) -> "Path":
        """The file this pattern names for the matched file."""
        folder, name = os.path.split(matched)
        stem = os.path.splitext(name)[0]
        values = {"file": matched, "dir": folder, "stem": stem}
        # One pass: a matched path holding "{stem}" is not filled in again.
        return Path(re.sub(r"\{(file|dir|stem)\}", lambda m: values[m.group(1)], self.pattern))

    def __str__(self) -> str:
        return self.pattern


FILE = FilePattern("{file}")

File = Union[Path, Url, SelfFile, FilePattern]


def as_file(file: File | str | os.PathLike[str]) -> File:
    if isinstance(file, (Path, Url, SelfFile, FilePattern)):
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
    if isinstance(file, FilePattern):
        return {"kind": "pattern", "pattern": file.pattern}
    if isinstance(file, Url):
        return {"kind": "url", "url": file.url, "sha256": file.sha256, "sizeBytes": file.size_bytes}
    if self_path is not None and os.path.abspath(os.fspath(self_path)) == file.path:
        return {"kind": "self"}
    return {"kind": "path", "path": _relative(file.path, base)}


_FIELDS = {"path": {"kind", "path"}, "url": {"kind", "url", "sha256", "sizeBytes"}, "self": {"kind"},
           "pattern": {"kind", "pattern"}}
_DRIVE = re.compile(r"^[A-Za-z]:[/\\]")


_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def check_relative(text: str, what: str) -> None:
    """A path a confined document may hold (section 4.1): relative, and not
    leaving the document's folder by "..", nor a network path or a scheme."""
    if text.startswith(("/", "\\")) or _SCHEME.match(text):
        raise SpecError(f"{what} {text!r} is absolute, a network path or a URL; a document loaded confined names "
                        "files by paths relative to its folder")
    depth = 0
    for segment in re.split(r"[/\\]", text):
        if segment == "..":
            depth -= 1
            if depth < 0:
                raise SpecError(f"{what} {text!r} leads out of its document's folder, which a document loaded "
                                "confined may not")
        elif segment not in ("", "."):
            depth += 1


def file_from_json(
    obj: Any, *, base: str | os.PathLike[str] | None = None, self_path: str | os.PathLike[str] | None = None,
    confine: bool = False,
) -> File:
    """Reads the JSON form. Relative paths are taken from `base` (default the
    current folder); `self` becomes `self_path` when it is known. With
    `confine`, a path must be relative and stay within `base`."""
    if not isinstance(obj, dict):
        raise SpecError("a file is a JSON object")
    kind = obj.get("kind")
    if kind in _FIELDS:
        _expect_object(obj, f"a {kind} file", _FIELDS[kind])
    if kind == "path":
        path = _required(obj, "path", str, "file")
        if confine:
            check_relative(path, "the file")
        if _DRIVE.match(path) and os.name != "nt":
            raise SpecError(f"{path} is a path on another computer's drive")
        if base is not None and not os.path.isabs(path):
            path = os.path.join(os.fspath(base), path)
        return Path(path)
    if kind == "url":
        return Url(_required(obj, "url", str, "file"), _required(obj, "sha256", str, "file"), _required(obj, "sizeBytes", int, "file"))
    if kind == "self":
        return Path(self_path) if self_path is not None else SELF
    if kind == "pattern":
        return FilePattern(_required(obj, "pattern", str, "file"))
    raise SpecError(f"a file's kind is path, url, self or pattern, not {kind!r}")
