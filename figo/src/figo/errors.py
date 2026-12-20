"""What figo refuses. Every error names where it is: a place in the
document (`figure.panels[0].artists[2].colormap`), an entry of a package,
or both."""

from __future__ import annotations


class Error(Exception):
    """Anything figo refuses. `path` is the place in the document, or "" for
    the package or document as a whole."""

    def __init__(self, path: str, text: str) -> None:
        self.path = path
        self.text = text
        super().__init__(f"{path}: {text}" if path else text)


class FormatError(Error):
    """The document breaks a rule of the format (doc/figo-format.md, sections 1 to 12)."""


class DataError(Error):
    """The document does not fit its datasets (section 13)."""


class PackageError(Error):
    """A package's entries are not those of a figure package, or it cannot be written (section 2)."""


__all__ = ["DataError", "Error", "FormatError", "PackageError"]
