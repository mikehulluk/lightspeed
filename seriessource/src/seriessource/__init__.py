"""seriessource: describe recorded array data where it lies.

Built so far (doc/seriessource.md, section 16): level-1 specs for
HDF5, `.npy` and raw binary files (step 1) and CSV columns (step 2), with
block checks, extents, the checks made at every open, and downloads of
`https` files.
"""

from .arrays import (
    ArrayReader,
    ArraySpec,
    ArraySource,
    Block,
    BlockCheck,
    Hdf5,
    IdentifiedArray,
    Npy,
    Raw,
    StringReader,
    StringSource,
    array_from_json,
)
from .canonical import canonical, digest
from .csvarrays import DATA_TYPES, CsvBlock, CsvCheck, CsvColumn, CsvFormat
from .fetching import download_folder, downloads
from .errors import (
    Error,
    FollowerConflictError,
    RowsLostError,
    SourceChangedError,
    SourceMissingError,
    SourceRewrittenError,
    SpecError,
)
from .files import SELF, Path, SelfFile, Url
from .hashing import BLOCK_ROWS

__all__ = [
    "ArrayReader", "ArraySource", "ArraySpec", "CsvBlock", "CsvCheck", "CsvColumn", "CsvFormat", "DATA_TYPES", "BLOCK_ROWS", "Block", "BlockCheck", "Error", "FollowerConflictError", "Hdf5", "IdentifiedArray",
    "Npy", "Path", "Raw", "RowsLostError", "SELF", "SelfFile", "SourceChangedError", "SourceMissingError",
    "SourceRewrittenError", "SpecError", "StringReader", "StringSource", "Url", "array_from_json", "canonical",
    "digest", "download_folder", "downloads",
]
