"""seriessource: describe recorded array data where it lies.

Built so far (doc/seriessource.md, section 16): level-1 specs for
HDF5, `.npy` and raw binary files (step 1) and CSV columns (step 2), with
block checks, extents, the checks made at every open, and downloads of
`https` files, with sign-in (step D); level-2 `RecordingSpec`s, read lazily, with helpers (step 3); level-3
templates, scanned and followed (step 4); `RecordingWriter`, with rollover and
templates over files that hold their own spec (step 7). A table's rows are
ordered along its x column, stored or a `Range` (2026-12-19). Two-dimensional
arrays (`Array2D`) and a recording's `images`, written with `out.image`
(section 18, 2026-12-19).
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
from .arrays2d import Array2D, Array2DReader, ValueBlock, ValueCheck
from .axes import axis_kind
from .bundling import bundle
from .colors import is_color
from .canonical import canonical, digest
from .csvarrays import DATA_TYPES, CsvBlock, CsvCheck, Csv, CsvFormat
from . import signin
from .fetching import MAX_TRIES, delete_downloads, download_folder, downloads, fetch, user_cache_folder
from .errors import (
    format_size,
    DownloadCancelled,
    DownloadRefused,
    Error,
    FollowerConflictError,
    JsonError,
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
from .jsontext import read_json
from .files import EXTENSIONS, FILE, SELF, FilePattern, Path, SelfFile, Url
from .hashing import BLOCK_ROWS, is_sha256
from .helpers import from_csv, from_hdf5, from_npy, from_raw
from .images import Image, ImageAxis, ImageAxisReader, ImageReader
from .ranges import Range
from .reading import ColumnSource, PartReader, RangeSource, Recording, TableReader
from .recordings import VALID_INVALID, Column, Columns, Part, RecordingSpec, StatusCode, Table, is_id, load
from .templates import Follow, Glob, RecordingSpecTemplate, TableTemplate
from .writer import CsvOptions, Every, EveryRows, Hdf5Options, RecordingWriter

__all__ = [
    "ArrayReader", "ArraySource", "ArraySpec", "CsvBlock", "CsvCheck", "Csv", "CsvFormat", "DATA_TYPES", "BLOCK_ROWS", "Block", "BlockCheck", "Error", "FollowerConflictError", "Hdf5", "IdentifiedArray",
    "Npy", "Path", "Raw", "RowsLostError", "SELF", "SelfFile", "SourceChangedError", "SourceMissingError",
    "SourceRewrittenError", "SpecError", "StringReader", "StringSource", "Url", "array_from_json", "canonical",
    "digest", "download_folder", "downloads",
    "DownloadCancelled", "DownloadRefused", "NeedsSignIn", "NoAccess", "NotDownloaded", "RetryLater", "SignInCancelled",
    "SignInDenied", "SignInError", "SignInExpired", "SignInRefused", "delete_downloads", "fetch", "signin",
    "Column", "ColumnSource", "Columns", "Part", "PartReader", "Range", "RangeSource", "Recording", "RecordingSpec",
    "StatusCode", "Table", "TableReader", "VALID_INVALID", "from_csv", "from_hdf5", "from_npy",
    "from_raw", "load",
    "EXTENSIONS", "FILE", "FilePattern", "Follow", "Glob", "RecordingSpecTemplate", "TableTemplate",
    "CsvOptions", "Every", "EveryRows", "Hdf5Options", "RecordingWriter", "bundle",
    "Array2D", "Array2DReader", "ValueBlock", "ValueCheck", "Image", "ImageAxis", "ImageAxisReader", "ImageReader",
    "axis_kind", "is_color", "format_size", "MAX_TRIES",
    "JsonError", "read_json", "is_id", "is_sha256", "user_cache_folder",
]
