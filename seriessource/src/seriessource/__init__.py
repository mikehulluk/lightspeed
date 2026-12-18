"""seriessource: describe recorded array data where it lies.

Built so far (doc/seriessource.md, section 16): level-1 specs for
HDF5, `.npy` and raw binary files (step 1) and CSV columns (step 2), with
block checks, extents, the checks made at every open, and downloads of
`https` files, with sign-in (step D); level-2 `RecordingSpec`s, read lazily, with helpers (step 3); level-3
templates, scanned and followed (step 4); `RecordingWriter`, with rollover and
templates over files that hold their own spec (step 7).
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
from .bundling import bundle
from .canonical import canonical, digest
from .csvarrays import DATA_TYPES, CsvBlock, CsvCheck, CsvColumn, CsvFormat
from . import signin
from .fetching import delete_downloads, download_folder, downloads, fetch
from .errors import (
    DownloadCancelled,
    DownloadRefused,
    Error,
    FollowerConflictError,
    NeedsSignIn,
    NoAccess,
    NotDownloaded,
    RetryLater,
    RowsLostError,
    SourceChangedError,
    SourceMissingError,
    SignInCancelled,
    SignInDenied,
    SignInError,
    SignInExpired,
    SignInRefused,
    SourceRewrittenError,
    SpecError,
)
from .files import EXTENSIONS, FILE, SELF, FilePattern, Path, SelfFile, Url
from .hashing import BLOCK_ROWS
from .helpers import from_csv, from_hdf5, from_npy, from_raw
from .reading import ColumnSource, PartReader, Recording, TableReader
from .recordings import VALID_INVALID, Column, Columns, Part, RecordingSpec, StatusCode, Table, load
from .templates import Follow, Glob, RecordingSpecTemplate, TableTemplate
from .writer import CsvOptions, Every, EveryRows, Hdf5Options, RecordingWriter
from .timeindex import (
    IrregularArray,
    IrregularCalendar,
    IrregularTime,
    NoIndex,
    PartIndex,
    RegularCalendar,
    RegularFloat,
    RegularInt,
    RegularTime,
)

__all__ = [
    "ArrayReader", "ArraySource", "ArraySpec", "CsvBlock", "CsvCheck", "CsvColumn", "CsvFormat", "DATA_TYPES", "BLOCK_ROWS", "Block", "BlockCheck", "Error", "FollowerConflictError", "Hdf5", "IdentifiedArray",
    "Npy", "Path", "Raw", "RowsLostError", "SELF", "SelfFile", "SourceChangedError", "SourceMissingError",
    "SourceRewrittenError", "SpecError", "StringReader", "StringSource", "Url", "array_from_json", "canonical",
    "digest", "download_folder", "downloads",
    "DownloadCancelled", "DownloadRefused", "NeedsSignIn", "NoAccess", "NotDownloaded", "RetryLater", "SignInCancelled",
    "SignInDenied", "SignInError", "SignInExpired", "SignInRefused", "delete_downloads", "fetch", "signin",
    "Column", "ColumnSource", "Columns", "IrregularArray", "IrregularCalendar", "IrregularTime", "NoIndex", "Part",
    "PartIndex", "PartReader", "Recording", "RecordingSpec", "RegularCalendar", "RegularFloat", "RegularInt",
    "RegularTime", "StatusCode", "Table", "TableReader", "VALID_INVALID", "from_csv", "from_hdf5", "from_npy",
    "from_raw", "load",
    "EXTENSIONS", "FILE", "FilePattern", "Follow", "Glob", "RecordingSpecTemplate", "TableTemplate",
    "CsvOptions", "Every", "EveryRows", "Hdf5Options", "RecordingWriter", "bundle",
]
