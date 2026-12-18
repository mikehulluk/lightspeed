"""Every error seriessource raises (doc/seriessource.md, section 4.2)."""

from __future__ import annotations


class Error(Exception):
    """Base of every seriessource error."""


class SpecError(Error, ValueError):
    """The spec is malformed or inconsistent."""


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
