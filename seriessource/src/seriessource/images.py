"""Level 2, images: a recording's `images` beside its tables
(doc/seriessource.md, section 18.2).

An `Image` is one `Array2D` with what its values mean (a type, a unit,
categories) and, for its rows and its columns, an `ImageAxis`: an optional
name, unit and coordinates (positions, a range of centres, stored centres
or stored edges), numbers or moments. No parts, joins, templates or
following: an image is one whole array in one file.
"""

from __future__ import annotations

import threading
from dataclasses import KW_ONLY, dataclass, fields
from fractions import Fraction
from typing import Any, Mapping

import numpy as np

from .arrays import ArraySpec, array_from_json
from .jsontext import _all_safe, _expect_object, _optional, _required
from .arrays2d import OPEN_TYPES, Array2D, Array2DReader, _region, array2d_from_json
from .csvarrays import Csv
from .errors import Error, SourceChangedError, SpecError
from .ranges import Range, RangeX, exact, parse_duration, parse_moment, parse_number

AXIS_TYPES = ("double", "datetime")
_TEXT = ("name", "unit", "label", "description")


def _moment_like(text: str) -> bool:
    return len(text) > 10 and text[4:5] == "-" and "T" in text


@dataclass(frozen=True)
class ExactRange:
    """An axis's range of centres, exactly: cell i's centre is `start + i ×
    step`, `Fraction`s of a second (a `datetime` axis, `start` since
    1970-01-01T00:00:00Z) or of the axis's unit."""

    start: Fraction
    step: Fraction


# --- axes -------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ImageAxis:
    """An image's row axis (down its rows, the first index) or column axis
    (along each row, the second): an optional `name`, `unit`, `label` and
    `description`; `dtype` `double` (the default) or `datetime` (from a
    range's start when not given); and at most one of `centres` (an
    `ss.Range`, or a 1-D level-1 array of one value a cell) or `edges` (a
    1-D level-1 array of one more). Neither: positions 0 to n − 1. The
    writer (`out.image`) also takes a numpy array for either, which it
    stores."""

    name: str | None = None
    _: KW_ONLY
    unit: str | None = None
    label: str | None = None
    description: str | None = None
    dtype: str | None = None
    centres: Any = None
    edges: Any = None

    def __post_init__(self) -> None:
        where = "an image axis" if self.name is None else f"image axis {self.name!r}"
        for name in _TEXT:
            if getattr(self, name) is not None and not isinstance(getattr(self, name), str):
                raise SpecError(f"{where}: {name} is text")
        if self.centres is not None and self.edges is not None:
            raise SpecError(f"{where}: give centres or edges, not both")
        if isinstance(self.edges, Range):
            raise SpecError(f"{where}: a range is centres: give centres=, half a step in from the first edge")
        coordinates = self.coordinates
        dtype = self.dtype
        if dtype is None:
            if isinstance(coordinates, Range):
                dtype = "datetime" if _moment_like(coordinates.start) else "double"
            elif isinstance(coordinates, np.ndarray):
                dtype = "datetime" if coordinates.dtype.kind == "M" else "double"
            elif isinstance(coordinates, ArraySpec) and getattr(coordinates, "unit", None) is not None:
                dtype = "datetime"
            else:
                dtype = "double"
        if dtype not in AXIS_TYPES:
            raise SpecError(f"{where}: an axis's dtype is double or datetime, not {dtype!r} (dates, calendar periods "
                            "and text are not image coordinates)")
        object.__setattr__(self, "dtype", dtype)
        if isinstance(coordinates, Range):
            if coordinates.start_row:
                raise SpecError(f"{where}: an axis's range has no startRow: its start is cell 0's centre")
            self._resolve(coordinates, where)
        elif isinstance(coordinates, np.ndarray):
            object.__setattr__(self, self.stored_as, _memory_coordinates(coordinates, dtype, where))
        elif coordinates is not None:
            if not isinstance(coordinates, ArraySpec) or isinstance(coordinates, Csv):
                raise SpecError(f"{where}: {self.stored_as} is " +
                                ("an ss.Range or " if self.stored_as == "centres" else "") +
                                f"a 1-D array (ss.Hdf5, ss.Npy, ss.Raw), not {type(coordinates).__name__}")
            if getattr(coordinates, "unit", None) is not None and dtype != "datetime":
                raise SpecError(f"{where}: its {self.stored_as} count {coordinates.unit} from {coordinates.origin}, so "
                                "they are moments: give dtype=\"datetime\"")
        _all_safe({name: getattr(self, name) for name in _TEXT}, where)

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, ImageAxis):
            return NotImplemented
        for field in fields(self):
            a, b = getattr(self, field.name), getattr(other, field.name)
            if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
                if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype
                        and np.array_equal(a, b)):
                    return False
            elif a != b:
                return False
        return True

    __hash__ = None  # type: ignore[assignment]

    @property
    def coordinates(self) -> Any:
        """Its centres or its edges, whichever is given; None for positions."""
        return self.centres if self.centres is not None else self.edges

    @property
    def stored_as(self) -> str | None:
        """"centres", "edges", or None (positions)."""
        return "centres" if self.centres is not None else "edges" if self.edges is not None else None

    def _resolve(self, value: Range, where: str) -> RangeX:
        what = f"{where}, its range"
        if self.dtype == "datetime":
            if not _moment_like(value.start):
                raise SpecError(f"{what}: a datetime axis's range starts at a moment, such as "
                                f"\"2026-12-18T09:00:00Z\", not {value.start!r}")
            first, step = parse_moment(value.start, f"{what} start"), parse_duration(value.step, f"{what} step")
            if step <= 0:
                raise SpecError(f"{what}: a datetime axis steps up: its step is more than 0, not {value.step!r}")
            return RangeX("moment", first, step, "datetime")
        if _moment_like(value.start):
            raise SpecError(f"{what} starts at a moment, {value.start!r}, so the axis is datetime, not double")
        first, step = parse_number(value.start, f"{what} start"), parse_number(value.step, f"{what} step")
        if step == 0:
            raise SpecError(f"{what}: its step is not 0")
        return RangeX("number", first, step, "double")

    def _exact_range(self) -> ExactRange | None:
        """Its range of centres, exactly; None if it has none."""
        if not isinstance(self.centres, Range):
            return None
        resolved = self._resolve(self.centres, "an image axis")
        return ExactRange(resolved.first, resolved.step)

    def _stored_length(self) -> int | None:
        """How many values its stored coordinates have, when known without
        opening a file."""
        coordinates = self.coordinates
        if isinstance(coordinates, np.ndarray):
            return len(coordinates)
        if isinstance(coordinates, ArraySpec) and coordinates.rows is not None:
            return coordinates.rows[1] - coordinates.rows[0]
        return None

    def to_json(self, *, base: Any = None, self_path: Any = None) -> dict[str, Any]:
        obj: dict[str, Any] = {name: getattr(self, name) for name in _TEXT if getattr(self, name) is not None}
        if self.dtype == "datetime":
            obj["dtype"] = "datetime"
        coordinates = self.coordinates
        if isinstance(coordinates, np.ndarray):
            raise SpecError("an image axis holding a numpy array is written with out.image; a spec names stored "
                            "arrays or ranges")
        if coordinates is not None:
            obj[self.stored_as] = coordinates.to_json(base=base, self_path=self_path)
        return obj

    @classmethod
    def from_json(cls, obj: Any, *, base: Any = None, self_path: Any = None, confine: bool | str = False) -> "ImageAxis":
        _expect_object(obj, "an image axis", {*_TEXT, "dtype", "centres", "edges"})
        where = "an image axis"
        found = {}
        for key in ("centres", "edges"):
            value = obj.get(key)
            if value is None:
                continue
            if isinstance(value, dict) and value.get("kind") == "range":
                found[key] = Range.from_json(value)
            else:
                found[key] = array_from_json(value, base=base, self_path=self_path, confine=confine)
        return cls(**{name: _optional(obj, name, str, where) for name in _TEXT},
                   dtype=_optional(obj, "dtype", str, where), **found)

    def _identity_json(self) -> dict[str, Any]:
        """Its type and coordinates (a range exactly, an array's identity),
        as dataSha256 holds them; never its name, unit, label or
        description."""
        obj: dict[str, Any] = {"dtype": self.dtype}
        coordinates = self.coordinates
        if isinstance(coordinates, Range):
            resolved = self._resolve(coordinates, "an image axis")
            key = "moment" if resolved.kind == "moment" else "value"
            obj["centres"] = {"kind": "range", "first": {key: exact(resolved.first)}, "step": exact(resolved.step)}
        elif coordinates is not None:
            obj[self.stored_as] = coordinates.identity(self.dtype)
        return obj


def _memory_coordinates(values: np.ndarray, dtype: str, where: str) -> np.ndarray:
    """A numpy array of coordinates the writer will store: 1-D, float (a
    double axis) or datetime64 (a datetime axis), finite, strictly
    monotonic; kept as a read-only copy."""
    if values.ndim != 1:
        raise SpecError(f"{where}: coordinates are a 1-D array, not shape {values.shape}")
    if isinstance(values, np.ma.MaskedArray):
        raise SpecError(f"{where}: coordinates have no missing values: not a masked array")
    if dtype == "datetime":
        if values.dtype.kind != "M":
            raise SpecError(f"{where}: a datetime axis's coordinates are datetime64, not {values.dtype}")
        values = values.astype("datetime64[ns]")
    elif values.dtype.kind != "f" or values.dtype.itemsize not in (4, 8):
        raise SpecError(f"{where}: a double axis's coordinates are float32 or float64, not {values.dtype}: convert "
                        "them with .astype(float)")
    values = np.array(values, copy=True)
    check_coordinates(values, dtype, where)
    values.flags.writeable = False
    return values


def check_coordinates(values: np.ndarray, dtype: str, where: str) -> None:
    """Finite and strictly increasing or decreasing (a datetime axis:
    increasing), or SpecError (which a reader of stored coordinates turns
    into SourceChangedError)."""
    error = SpecError
    if dtype == "datetime":
        numbers = values.astype("datetime64[ns]").view(np.int64)
        if np.isnat(values).any():
            raise error(f"{where}: its coordinates hold NaT, which is no moment")
        if len(numbers) > 1 and not (np.diff(numbers) > 0).all():
            raise error(f"{where}: a datetime axis's coordinates increase strictly")
        return
    if not np.isfinite(values).all():
        raise error(f"{where}: its coordinates hold NaN or infinity; every cell has a place")
    if len(values) > 1:
        steps = np.diff(values.astype(np.float64))
        if not ((steps > 0).all() or (steps < 0).all()):
            raise error(f"{where}: its coordinates increase strictly or decrease strictly")


# --- images -----------------------------------------------------------------------


@dataclass(frozen=True)
class Image:
    """A recording's image (section 18.2): `name`, `values` (an
    `ss.Array2D`), `dtype` (double, integer, natural, boolean, or category
    with `categories`), optional `unit`, `label`, `description`, and its
    `row_axis` and `column_axis` (`ss.ImageAxis`; None is positions)."""

    name: str
    values: Array2D
    _: KW_ONLY
    dtype: str = "double"
    unit: str | None = None
    label: str | None = None
    description: str | None = None
    categories: Mapping[int, str] | None = None
    row_axis: ImageAxis | None = None
    column_axis: ImageAxis | None = None

    def __post_init__(self) -> None:
        from .recordings import Column

        if not isinstance(self.name, str) or not self.name:
            raise SpecError("an image has a name")
        where = f"image {self.name!r}"
        if not isinstance(self.values, Array2D):
            raise SpecError(f"{where}: values is an ss.Array2D, not {type(self.values).__name__}")
        if self.dtype not in OPEN_TYPES:
            raise SpecError(f"{where}: dtype is one of {', '.join(OPEN_TYPES)}, not {self.dtype!r}")
        if self.dtype == "category" and self.categories is None:
            raise SpecError(f"{where} is a category image: give its categories, code: label")
        # Text, units and categories follow a column's rules.
        column = Column(self.name, self.dtype, label=self.label, unit=self.unit, description=self.description, categories=self.categories)
        object.__setattr__(self, "categories", column.categories)
        for name in ("row_axis", "column_axis"):
            axis = getattr(self, name)
            if axis is None:
                axis = ImageAxis()
            if not isinstance(axis, ImageAxis):
                raise SpecError(f"{where}: {name} is an ss.ImageAxis, not {type(axis).__name__}")
            if isinstance(axis.coordinates, np.ndarray):
                raise SpecError(f"{where}: its {_KEYS[name]} holds a numpy array, which only out.image takes (and "
                                "stores); a spec names a stored array or a range")
            object.__setattr__(self, name, axis)
        if self.values.shape is not None:
            for name, count in (("row_axis", self.values.shape[0]), ("column_axis", self.values.shape[1])):
                axis = getattr(self, name)
                check_length(axis, axis._stored_length(), count, f"{where}, {_KEYS[name]}", SpecError)

    @property
    def _open_type(self) -> str:
        """The type its values are opened as: category codes are integers."""
        return "integer" if self.dtype == "category" else self.dtype

    def axes(self) -> list[tuple[str, ImageAxis]]:
        return [("rowAxis", self.row_axis), ("columnAxis", self.column_axis)]

    def arrays(self) -> list[tuple[str, Any]]:
        """(where, level-1 spec) for every file it reads: its values, then
        its axes' stored coordinates."""
        found: list[tuple[str, Any]] = [("values", self.values)]
        for key, axis in self.axes():
            if isinstance(axis.coordinates, ArraySpec):
                found.append((f"{key} {axis.stored_as}", axis.coordinates))
        return found

    def changed(self, change: Any) -> "Image":
        """The same image with `change` applied to every level-1 spec it reads."""
        from dataclasses import replace

        axes = {}
        for name in ("row_axis", "column_axis"):
            axis = getattr(self, name)
            if isinstance(axis.coordinates, ArraySpec):
                axis = replace(axis, **{axis.stored_as: change(axis.coordinates)})
            axes[name] = axis
        return replace(self, values=change(self.values), **axes)

    def to_json(self, *, base: Any = None, self_path: Any = None) -> dict[str, Any]:
        obj: dict[str, Any] = {"name": self.name, "dtype": self.dtype}
        for name in ("unit", "label", "description"):
            if getattr(self, name) is not None:
                obj[name] = getattr(self, name)
        if self.categories is not None:
            obj["categories"] = [{"code": code, "label": label} for code, label in self.categories.items()]
        obj["values"] = self.values.to_json(base=base, self_path=self_path)
        for key, axis in self.axes():
            if axis != ImageAxis():
                obj[key] = axis.to_json(base=base, self_path=self_path)
        return obj

    @classmethod
    def from_json(cls, obj: Any, *, base: Any = None, self_path: Any = None, confine: bool | str = False) -> "Image":
        _expect_object(obj, "an image", {"name", "dtype", "unit", "label", "description", "categories", "values",
                                         "rowAxis", "columnAxis"})
        name = _required(obj, "name", str, "an image")
        where = f"image {name!r}"
        categories = None
        if obj.get("categories") is not None:
            categories = {}
            for entry in _required(obj, "categories", list, where):
                _expect_object(entry, f"{where}'s category", {"code", "label"})
                code = _required(entry, "code", int, f"{where}'s category")
                if code in categories:
                    raise SpecError(f"{where} lists category code {code} twice")
                categories[code] = _required(entry, "label", str, f"{where}'s category")
        axes = {}
        for key, field_name in (("rowAxis", "row_axis"), ("columnAxis", "column_axis")):
            if obj.get(key) is not None:
                axes[field_name] = ImageAxis.from_json(obj[key], base=base, self_path=self_path, confine=confine)
        return cls(name, array2d_from_json(obj.get("values"), base=base, self_path=self_path, confine=confine),
                   dtype=_required(obj, "dtype", str, where), unit=_optional(obj, "unit", str, where),
                   label=_optional(obj, "label", str, where), description=_optional(obj, "description", str, where), categories=categories,
                   **axes)

    def _identity_json(self) -> dict[str, Any]:
        """What dataSha256 holds of it: its name, type, categories, values'
        identity and its axes' types and coordinates."""
        obj: dict[str, Any] = {"name": self.name, "dtype": self.dtype}
        if self.categories is not None:
            obj["categories"] = [{"code": code, "label": label} for code, label in sorted(self.categories.items())]
        obj["values"] = self.values.identity(self._open_type)
        for key, axis in self.axes():
            obj[key] = axis._identity_json()
        return obj


_KEYS = {"row_axis": "rowAxis", "column_axis": "columnAxis"}


def check_length(axis: ImageAxis, length: int | None, cells: int, where: str, error: type) -> None:
    """Stored coordinates of `length` values for `cells` cells: one each
    (centres), or one more (edges)."""
    if length is None or axis.stored_as is None:
        return
    wanted = cells if axis.stored_as == "centres" else cells + 1
    if length != wanted:
        what = "rows" if where.endswith("rowAxis") else "columns"
        raise error(f"{where} {axis.stored_as} has {length:,} values: {cells:,} {what} need {wanted:,} "
                    f"{axis.stored_as}")


# --- reading ----------------------------------------------------------------------


class ImageAxisReader:
    """An image axis, read: `dtype`, `range` (exact start and step, or
    None), `centres()` and `edges()` (float64, or datetime64[ns] for a
    datetime axis). `axis` is the `ss.ImageAxis`."""

    def __init__(self, image: "ImageReader", axis: ImageAxis, key: str, dimension: int) -> None:
        self.axis = axis
        self.dtype = axis.dtype
        self.range = axis._exact_range()
        self._image, self._key, self._dimension = image, key, dimension
        self._stored: np.ndarray | None = None

    @property
    def count(self) -> int:
        """Its cells: the image's rows (row axis) or columns (column axis)."""
        return self._image.shape[self._dimension]

    def _where(self) -> str:
        return f"image {self._image.name!r}, {self._key}"

    def _read_stored(self) -> np.ndarray:
        if self._stored is None:
            from .reading import _marked

            array = self.axis.coordinates
            where = self._where()
            with self._image._recording._lock, _marked(array):
                self._image._recording._check_open()
                with array.open(self.dtype) as reader:
                    check_length(self.axis, reader.length, self.count, where, SourceChangedError)
                    values = reader.read(0, reader.length)
                try:
                    check_coordinates(values, self.dtype, where)
                except SpecError as error:
                    raise SourceChangedError(str(error)) from None
            values.flags.writeable = False
            self._stored = values
        return self._stored

    def _range_values(self, shift: Fraction, count: int) -> np.ndarray:
        resolved = self.axis._resolve(self.axis.centres, "an image axis")
        try:
            return RangeX(resolved.kind, resolved.first + shift * resolved.step, resolved.step,
                          resolved.dtype).values(0, count)
        except Error as error:
            raise Error(f"{self._where()}: {error}") from None

    def centres(self) -> np.ndarray:
        """Each cell's centre: stored centres as they are; the midpoints of
        stored edges; a range's exact values, rounded once; positions 0 to
        n − 1."""
        stored_as = self.axis.stored_as
        if stored_as is None:
            return np.arange(self.count, dtype=np.float64)
        if isinstance(self.axis.centres, Range):
            return self._range_values(Fraction(0), self.count)
        values = self._read_stored()
        if stored_as == "centres":
            return values.copy()
        return _midpoints(values, self.dtype)

    def edges(self) -> np.ndarray:
        """Where each cell begins and ends, n + 1 values: stored edges as
        they are; between stored centres their midpoints, the ends half a
        neighbour's step out; a range's half a step either side of its
        centres; positions −0.5 to n − 0.5. One cell of stored centres has
        no edges (ValueError)."""
        stored_as = self.axis.stored_as
        if stored_as is None:
            return np.arange(self.count + 1, dtype=np.float64) - 0.5
        if isinstance(self.axis.centres, Range):
            return self._range_values(Fraction(-1, 2), self.count + 1)
        values = self._read_stored()
        if stored_as == "edges":
            return values.copy()
        if len(values) < 2:
            raise ValueError(f"{self._where()} has one cell and stored centres, so its edges are not known: store "
                             "edges")
        inner = _midpoints(values, self.dtype)
        if self.dtype == "datetime":
            numbers = values.view(np.int64)
            ints = inner.view(np.int64)
            first = numbers[0] - (numbers[1] - numbers[0]) // 2
            last = numbers[-1] + (numbers[-1] - numbers[-2]) // 2
            return np.concatenate([[first], ints, [last]]).astype(np.int64).view("datetime64[ns]")
        first = values[0] - (values[1] - values[0]) / 2
        last = values[-1] + (values[-1] - values[-2]) / 2
        return np.concatenate([[first], inner, [last]])

    def __repr__(self) -> str:
        return f"<ImageAxisReader {self._where()}: {self.axis.stored_as or 'positions'}>"


def _midpoints(values: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "datetime":
        numbers = values.view(np.int64)
        return (numbers[:-1] + (numbers[1:] - numbers[:-1]) // 2).view("datetime64[ns]")
    values = values.astype(np.float64)
    return values[:-1] + (values[1:] - values[:-1]) / 2


class ImageReader:
    """An image of an open recording (section 18.2): `shape`, `dtype`,
    `read(rows=, columns=)`, and its `row_axis` and `column_axis`
    (`ImageAxisReader`s). Its files are opened when first read, and closed
    with the recording. `image` is the `ss.Image`."""

    def __init__(self, recording: Any, image: Image) -> None:
        self.image = image
        self._recording = recording
        self._reader: Array2DReader | None = None
        self.row_axis = ImageAxisReader(self, image.row_axis, "rowAxis", 0)
        self.column_axis = ImageAxisReader(self, image.column_axis, "columnAxis", 1)

    @property
    def name(self) -> str:
        return self.image.name

    def _values(self) -> Array2DReader:
        from .reading import _marked

        with self._recording._lock:
            self._recording._check_open()
            if self._reader is None:
                with _marked(self.image.values):
                    self._reader = self.image.values.open(self.image._open_type)
            return self._reader

    @property
    def shape(self) -> tuple[int, int]:
        return self._values().shape

    @property
    def dtype(self) -> np.dtype:
        """As its type gives: float64 (double), int64 (integer, natural,
        category codes), uint8 (boolean)."""
        return self._values().dtype

    def read(self, rows: slice | None = None, columns: slice | None = None) -> np.ndarray:
        """The region `rows` × `columns` (slices of step 1, None for all),
        as its type gives it; a category code not listed raises."""
        from .reading import _marked

        reader = self._values()
        with self._recording._lock, _marked(self.image.values):
            self._recording._check_open()
            values = reader.read(rows, columns)
            if self.image.categories is not None:
                bad = ~np.isin(values, list(self.image.categories))
                if bad.any():
                    row, column = np.unravel_index(int(np.argmax(bad)), values.shape)
                    top = _region(rows, self.shape[0], "rows")[0]
                    left = _region(columns, self.shape[1], "columns")[0]
                    raise SourceChangedError(f"image {self.name!r}, row {top + row}, column {left + column}: category "
                                             f"code {int(values[row, column])} is not one of its categories")
        return values

    def close(self) -> None:
        reader, self._reader = self._reader, None
        if reader is not None:
            reader.close()

    def __repr__(self) -> str:
        return f"<ImageReader {self.name!r}>"


class ImageReaders(Mapping[str, ImageReader]):
    """A recording's images by name, each made when first asked for."""

    def __init__(self, recording: Any, images: Any) -> None:
        self._recording = recording
        self._images = {image.name: image for image in images}
        self._made: dict[str, ImageReader] = {}
        self._lock = threading.Lock()

    def __getitem__(self, name: str) -> ImageReader:
        if name not in self._images:
            raise KeyError(name)
        with self._lock:
            if name not in self._made:
                self._made[name] = ImageReader(self._recording, self._images[name])
            return self._made[name]

    def __iter__(self) -> Any:
        return iter(self._images)

    def __len__(self) -> int:
        return len(self._images)

    def close(self) -> None:
        with self._lock:
            made, self._made = list(self._made.values()), {}
        for reader in made:
            reader.close()


__all__ = ["ExactRange", "Image", "ImageAxis", "ImageAxisReader", "ImageReader"]
