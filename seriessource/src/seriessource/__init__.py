"""seriessource: describe recorded array data where it lies.

Level 1 specs one array of one file (`Hdf5`, `Npy`, `Raw`, `Csv`, and 2-D
`Array2D`); level 2 a recording (`RecordingSpec`: tables of typed columns
in parts, along an optional x column, and images); level 3 a template over
files that come and go (`RecordingSpecTemplate`). `RecordingWriter` writes
arrays and gives the spec that reads them; `downloads` fetches `https`
files; `read_json` and `write_json` are the one JSON reader and writer.
The reference is doc/seriessource.md.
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
    array_from_json,
)
from .arrays2d import Array2D, Array2DReader
from .axes import axis_kind
from .bundling import bundle
from .colors import is_color
from .canonical import canonical, digest
from .csvarrays import DATA_TYPES, CsvBlock, CsvCheck, Csv, CsvFormat
from . import signin
from .fetching import downloads, user_cache_folder
from .errors import (
    format_size,
    parse_size,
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
from .jsontext import read_json, write_json
from .files import EXTENSIONS, FILE, SELF, FilePattern, Path, SelfFile, Url
from .hashing import BLOCK_ROWS, is_sha256
from .helpers import from_csv, from_hdf5, from_npy, from_raw
from .images import Image, ImageAxis, ImageAxisReader, ImageReader
from .ranges import Period, Range
from .reading import ColumnReader, ColumnSource, PartReader, RangeSource, Recording, TableReader
from .recordings import VALID_ABSENT, Column, Columns, Images, Part, Tables, RecordingSpec, StatusCode, Table, is_id, load, load_template
from .templates import Follow, Glob, RecordingSpecTemplate, TableTemplate
from .writer import CsvOptions, Every, EveryRows, Hdf5Options, RecordingWriter, is_temporary

__all__ = [
    "ArrayReader", "ArraySource", "ArraySpec", "CsvBlock", "CsvCheck", "Csv", "CsvFormat", "DATA_TYPES", "BLOCK_ROWS", "Block", "BlockCheck", "Error", "FollowerConflictError", "Hdf5", "IdentifiedArray",
    "Npy", "Path", "Raw", "RowsLostError", "SELF", "SelfFile", "SourceChangedError", "SourceMissingError",
    "SourceRewrittenError", "SpecError", "Url", "array_from_json", "canonical",
    "digest", "downloads",
    "DownloadCancelled", "DownloadRefused", "NeedsSignIn", "NoAccess", "NotDownloaded", "RetryLater", "SignInCancelled",
    "SignInDenied", "SignInError", "SignInExpired", "SignInRefused", "signin",
    "Column", "ColumnReader", "ColumnSource", "Columns", "Images", "Tables", "Part", "PartReader", "Period", "Range", "RangeSource", "Recording", "RecordingSpec",
    "StatusCode", "Table", "TableReader", "VALID_ABSENT", "from_csv", "from_hdf5", "from_npy",
    "from_raw", "load", "load_template",
    "EXTENSIONS", "FILE", "FilePattern", "Follow", "Glob", "RecordingSpecTemplate", "TableTemplate",
    "CsvOptions", "Every", "EveryRows", "Hdf5Options", "RecordingWriter", "bundle",
    "Array2D", "Array2DReader", "Image", "ImageAxis", "ImageAxisReader", "ImageReader",
    "axis_kind", "is_color", "format_size", "is_temporary", "parse_size",
    "JsonError", "read_json", "write_json", "is_id", "is_sha256", "user_cache_folder",
]
