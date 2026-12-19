"""Figure packages on disk: a zip (`.pfig`) or a folder (`.pfigf`)
(doc/pfig-format.md, section 2).

A package holds `spec.json` (the document), `preview.png` (bytes its writer
drew; pfig never reads or draws one), each held dataset as
`datasets/<id>.ssrec`, with the files it names, and each GeoJSON file a
map's layers draw, `maps/<name>.geojson`. A zip's files are copied in
by `ss.bundle`, which verifies each copy against the recording's checks,
under `datasets/<id>/`; a folder's recordings name their files where they
are. Nothing else may be in a package.

A package may come from anyone, so reading one checks everything: a zip is
extracted whole into a scratch folder and its recordings loaded with
`confine=True` (no file outside the package); a folder's are loaded where
they are with `confine="checked"` (a file outside it only for an array with
block checks).

Writing is deterministic (zip entries in name order, each dated 1980-01-01
with mode 0644, HDF5 stored and the rest deflated) and atomic: a package is
written beside its target and takes its place only when whole.
"""

from __future__ import annotations

import builtins
import contextlib
import json
import os
import secrets
import shutil
import stat
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterator, Mapping

import seriessource as ss

from . import model as m
from .check import _check
from .codec import dumps, loads
from .errors import DataError, FormatError, PackageError

ZIP_SUFFIX = ".pfig"
FOLDER_SUFFIX = ".pfigf"
SPEC = "spec.json"
PREVIEW = "preview.png"
DATASETS = "datasets"
# What a GeoJSON file's top-level object may be (RFC 7946, section 3).
GEOJSON_TYPES = ("FeatureCollection", "Feature", "Point", "MultiPoint", "LineString", "MultiLineString", "Polygon",
                 "MultiPolygon", "GeometryCollection")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# A fixed time for every zip entry, so the same package zips to the same bytes.
_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
_CHUNK = 1 << 20


def dataset_path(dataset_id: str) -> str:
    """Where a held dataset's recording is in a package."""
    return f"{DATASETS}/{dataset_id}.ssrec"


def package_kind(path: str | os.PathLike[str]) -> str:
    """"zip" (`*.pfig`) or "folder" (`*.pfigf`); PackageError for any other name."""
    name = Path(path).name
    if name.endswith(FOLDER_SUFFIX) and len(name) > len(FOLDER_SUFFIX):
        return "folder"
    if name.endswith(ZIP_SUFFIX) and len(name) > len(ZIP_SUFFIX):
        return "zip"
    raise PackageError("", f"{path}: a figure package is named *{ZIP_SUFFIX} (a zip) or *{FOLDER_SUFFIX} (a folder)")


# --- reading ------------------------------------------------------------------------------


@dataclass
class OpenedPackage:
    """A package as read: its document, its held recordings by id (loaded
    and checked), its preview's bytes, and the bytes of each GeoJSON file
    its map's layers draw, by its path in the package (`maps/<name>.geojson`). Everything drawn from the held
    recordings has been checked against them (`pfig.check`); what is drawn
    from referenced ones is checked by whoever has them:
    `pfig.check(opened.package, {**opened.held, **theirs})`.

    A zip is read from a scratch folder, removed by `close()` (or at the end
    of a `with` block, or when the process ends); the held recordings read
    their files from it until then."""

    path: Path
    package: m.FigurePackage
    held: Mapping[str, ss.RecordingSpec]
    preview_png: bytes
    map_files: Mapping[str, bytes] = field(default_factory=dict)
    _scratch: tempfile.TemporaryDirectory[str] | None = field(default=None, repr=False)

    def close(self) -> None:
        if self._scratch is not None:
            self._scratch.cleanup()
            self._scratch = None

    def __enter__(self) -> "OpenedPackage":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def open(path: str | os.PathLike[str]) -> OpenedPackage:  # noqa: A001 - pfig.open, as the format reads
    """The figure package at `path`, checked: its entries, its document, its
    held recordings (each the one the document lists, every array with block
    checks) and everything drawn from them. FormatError, DataError or
    PackageError otherwise, naming the place."""
    package_path = Path(path)
    kind = package_kind(package_path)
    if kind == "folder":
        if not package_path.is_dir():
            raise PackageError("", f"{package_path}: not a folder")
        return _read(package_path, package_path, confine="checked", scratch=None)
    if not package_path.is_file() or not zipfile.is_zipfile(package_path):
        raise PackageError("", f"{package_path}: not a zip")
    scratch = tempfile.TemporaryDirectory(prefix="pfig-")
    try:
        _extract(package_path, Path(scratch.name))
        return _read(package_path, Path(scratch.name), confine=True, scratch=scratch)
    except BaseException:
        scratch.cleanup()
        raise


def check_member_name(name: Any, what: str) -> str:
    """A path inside a package: relative, forward slashes, nothing that climbs out."""
    if (not isinstance(name, str) or not name or "\\" in name or ":" in name or PurePosixPath(name).is_absolute()
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise PackageError("", f"{what}: {name!r} is not a path inside the package")
    return name


def _extract(archive_path: Path, root: Path) -> None:
    """Extracts a package's zip whole into `root`, refusing an entry whose
    name is not a path inside it, a folder or link entry, or a name given twice."""
    seen: set[str] = set()
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            folder = info.filename.endswith("/")
            if folder or stat.S_ISLNK(info.external_attr >> 16):
                raise PackageError("", f"{archive_path}: {info.filename!r} is a {'folder' if folder else 'link'} "
                                       "entry, which a figure package does not hold")
            name = check_member_name(info.filename, str(archive_path))
            if name in seen:
                raise PackageError("", f"{archive_path}: {name!r} is in the zip twice")
            seen.add(name)
            target = root.joinpath(*name.split("/"))
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, builtins.open(target, "xb") as sink:
                shutil.copyfileobj(source, sink, _CHUNK)


def _read(package_path: Path, root: Path, *, confine: bool | str,
          scratch: tempfile.TemporaryDirectory[str] | None) -> OpenedPackage:
    def missing(name: str) -> PackageError:
        return PackageError("", f"{package_path}: there is no {name} in the package")

    spec_file = root / SPEC
    if not spec_file.is_file():
        raise missing(SPEC)
    try:
        package = loads(spec_file.read_bytes())
    except FormatError as error:
        raise FormatError(error.path, f"{error.text} (in {package_path})") from None
    preview_file = root / PREVIEW
    if not preview_file.is_file():
        raise missing(PREVIEW)
    preview_png = preview_file.read_bytes()
    if not preview_png.startswith(PNG_SIGNATURE):
        raise PackageError("", f"{package_path}: {PREVIEW} is not a PNG")

    held: dict[str, ss.RecordingSpec] = {}
    allowed = {SPEC, PREVIEW}
    base = os.path.abspath(root)
    for index, dataset in enumerate(package.datasets):
        if not isinstance(dataset, m.HeldDataset):
            continue
        relative = dataset_path(dataset.id)
        where = f"{package_path}: {relative}"
        if not (root / relative).is_file():
            raise PackageError(f"datasets[{index}]", f"{package_path}: there is no {relative}, and the document "
                                                     f"lists {dataset.id!r} as held")
        try:
            spec = ss.load(root / relative, confine=confine)
            if not isinstance(spec, ss.RecordingSpec):
                raise PackageError(f"datasets[{index}]", f"{where} holds a {type(spec).__name__}, not a recording")
            spec.require_checked("a package's recordings have block checks on every array")
            files = spec.files()
        except ss.Error as error:
            raise PackageError(f"datasets[{index}]", f"{where}: {error}") from error
        held[dataset.id] = spec
        allowed.add(relative)
        for file in files:
            inside = os.path.relpath(os.path.abspath(file), base)
            if not inside.startswith(".." + os.sep) and inside != "..":
                allowed.add(PurePosixPath(*Path(inside).parts).as_posix())
    map_files: dict[str, bytes] = {}
    for index, layer in enumerate(package.figure.map.layers if package.figure.map is not None else ()):
        where = f"figure.map.layers[{index}].file"
        if layer.file not in map_files:
            if not (root / layer.file).is_file():
                raise PackageError(where, f"{package_path}: there is no {layer.file}, and the map draws it")
            map_files[layer.file] = check_geojson((root / layer.file).read_bytes(), f"{package_path}: {layer.file}",
                                                  where)
        allowed.add(layer.file)
    for entry in _entries(root):
        if entry not in allowed:
            raise PackageError("", f"{package_path}: {entry!r} is not an entry of a figure package (spec.json, "
                                   f"preview.png, each held dataset's .ssrec and the files it names, and the "
                                   f"GeoJSON files the map draws)")
    try:
        _check(package, held, partial=True, validated=True)  # each held recording's id and dataSha256 too
    except (DataError, FormatError) as error:
        raise type(error)(error.path, f"{error.text} (in {package_path})") from None
    return OpenedPackage(package_path, package, held, preview_png, map_files, scratch)


def check_geojson(data: Any, what: str, path: str = "") -> bytes:
    """`data`, the bytes of a GeoJSON file, if they are one: UTF-8 JSON
    without a byte order mark, NaN or Infinity, whose top-level object's
    `type` is one of `GEOJSON_TYPES`; PackageError at `path` otherwise."""
    if not isinstance(data, bytes):
        raise PackageError(path, f"{what}: a GeoJSON file is given as bytes, not {type(data).__name__}")
    try:
        text = data.decode("utf-8")
        if text.startswith("\ufeff"):
            raise ValueError("it starts with a byte order mark")
        obj = json.loads(text, parse_constant=_not_a_number)
    except ValueError as error:
        raise PackageError(path, f"{what} is not GeoJSON: {error}") from None
    kind = obj.get("type") if isinstance(obj, dict) else None
    if kind not in GEOJSON_TYPES:
        raise PackageError(path, f"{what} is not GeoJSON: its top-level object's type is one of "
                                 f"{', '.join(GEOJSON_TYPES)}, not {kind!r}")
    return data


def _not_a_number(name: str) -> Any:
    raise ValueError(f"{name} is not a JSON number")


def _entries(root: Path) -> Iterator[str]:
    """Every file and link in `root`, as a path inside it."""
    for folder, folders, files in os.walk(root):
        here = Path(folder).relative_to(root)
        links = [name for name in folders if os.path.islink(os.path.join(folder, name))]
        for name in sorted(files + links):
            yield (here / name).as_posix()


# --- writing ---------------------------------------------------------------------------------


def write(path: str | os.PathLike[str], package: m.FigurePackage, recordings: Mapping[str, ss.RecordingSpec], *,
          preview_png: bytes, map_files: Mapping[str, bytes] | None = None, overwrite: bool = False) -> Path:
    """Writes `package` as the figure package `path` (`*.pfig`, a zip;
    `*.pfigf`, a folder); returns `path`.

    `recordings` has a recording for each dataset the package lists, by id:
    the held ones are written into the package, the referenced ones are only
    checked against. Everything is checked first (`pfig.check`).
    `preview_png` is the PNG to hold, drawn by the caller. `map_files` has
    the bytes of each GeoJSON file the map's layers draw, by its `file`
    (`maps/<name>.geojson`), and nothing else. A zip holds a
    copy of every file the held recordings read, made by `ss.bundle`
    (verified against their checks), except `url` files, which stay remote;
    a folder's recordings name their files where they are."""
    target = Path(path)
    kind = package_kind(target)
    document = dumps(package)
    if not isinstance(preview_png, bytes) or not preview_png.startswith(PNG_SIGNATURE):
        raise PackageError("", f"{target}: preview_png is the bytes of a PNG")
    listed = {dataset.id for dataset in package.datasets}
    for given in recordings:
        if given not in listed:
            raise PackageError("", f"{target}: recording {given!r} is given, and the package lists no dataset of "
                                   "that id")
    _check(package, recordings, partial=False, validated=True)  # dumps checked the format
    map_files = dict(map_files or {})
    drawn = {layer.file for layer in (package.figure.map.layers if package.figure.map is not None else ())}
    for name in sorted(drawn | set(map_files)):
        if name not in map_files:
            raise PackageError("", f"{target}: the map draws {name}, and map_files does not give it")
        if name not in drawn:
            raise PackageError("", f"{target}: map_files gives {name!r}, and no layer of the map draws it")
        check_geojson(map_files[name], f"{target}: {name}")
    held = [recordings[dataset.id] for dataset in package.datasets if isinstance(dataset, m.HeldDataset)]
    for spec in held:
        if kind == "folder" or not spec.files():  # ss.bundle requires it of the rest
            _require_checked(spec, target)
    with _replacing(target, folder=kind == "folder", overwrite=overwrite) as staged:
        if kind == "folder":
            _write_folder(staged, target, document, preview_png, held, map_files)
        else:
            with tempfile.TemporaryDirectory(prefix="pfig-") as scratch:
                members: dict[str, Path | bytes] = {SPEC: document, PREVIEW: preview_png, **map_files}
                for spec in held:
                    members.update(_bundled(spec, Path(scratch), target))
                _write_zip(staged, members)
    return target


def _require_checked(spec: ss.RecordingSpec, target: Path) -> None:
    try:
        spec.require_checked("a package's recordings have block checks on every array")
    except ss.Error as error:
        raise PackageError("", f"{target}: dataset {spec.id!r}: {error}") from error


def _write_folder(staged: Path, target: Path, document: bytes, preview_png: bytes,
                  held: list[ss.RecordingSpec], map_files: Mapping[str, bytes]) -> None:
    inside = os.path.abspath(target) + os.sep
    for spec in held:
        for file in spec.files():
            if os.path.abspath(file).startswith(inside):
                raise PackageError("", f"{target}: dataset {spec.id!r} reads {file}, inside the package it would "
                                       "replace: write it as a zip, or keep its files elsewhere")
        (staged / DATASETS).mkdir(exist_ok=True)
        spec.save(staged / dataset_path(spec.id))
    (staged / SPEC).write_bytes(document)
    (staged / PREVIEW).write_bytes(preview_png)
    for name, data in map_files.items():
        (staged / name).parent.mkdir(exist_ok=True)
        (staged / name).write_bytes(data)


def _bundled(spec: ss.RecordingSpec, scratch: Path, target: Path) -> dict[str, Path | bytes]:
    """The entries of `spec` in a zip: its `.ssrec`, and a verified copy of
    each local file it reads under `datasets/<id>/`."""
    datasets = scratch / DATASETS
    datasets.mkdir(exist_ok=True)
    document = scratch / dataset_path(spec.id)
    if spec.files() and spec.urls():
        raise PackageError("", f"{target}: dataset {spec.id!r} reads urls and files on this computer: a package "
                               "copies its files in and leaves its urls remote, so it holds one or the other")
    if not spec.files():
        spec.save(document)
    else:
        try:
            ss.bundle(spec, datasets / spec.id, document)
        except ss.Error as error:
            raise PackageError("", f"{target}: dataset {spec.id!r}: {error}") from error
    found: dict[str, Path | bytes] = {}
    for item in sorted(datasets.rglob("*")):
        relative = item.relative_to(scratch).as_posix()
        if item.is_file() and (relative == dataset_path(spec.id) or relative.startswith(f"{DATASETS}/{spec.id}/")):
            found[relative] = item
    return found


@contextlib.contextmanager
def _replacing(target: Path, *, folder: bool, overwrite: bool) -> Iterator[Path]:
    """Where to write what takes `target`'s place: a new folder (`folder`)
    or the path of a new file, beside `target`, so a folder's relative paths
    name what they will from `target`. It takes `target`'s place only once
    written whole; whatever goes wrong leaves `target` as it was."""
    if (target.exists() or target.is_symlink()) and not overwrite:
        raise FileExistsError(f"{target} already exists; pass overwrite=True to replace it")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(f".{target.name}.{secrets.token_hex(6)}")
    staging.mkdir()
    staged = staging if folder else staging / target.name
    try:
        yield staged
        _sync(staged)
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        elif target.exists() or target.is_symlink():
            target.unlink()
        os.replace(staged, target)
        _sync_folder(target.parent)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _sync(path: Path) -> None:
    """Puts `path`, a file or a folder and all in it, on the disk."""
    for item in [path, *path.rglob("*")] if path.is_dir() else [path]:
        if item.is_dir():
            _sync_folder(item)
        else:
            handle = os.open(item, os.O_RDONLY)
            try:
                os.fsync(handle)
            finally:
                os.close(handle)


def _sync_folder(folder: Path) -> None:
    """Puts a folder's entries on the disk (where the system can)."""
    try:
        handle = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(handle)
    except OSError:
        pass
    finally:
        os.close(handle)


def _write_zip(path: Path, members: Mapping[str, Path | bytes]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name in sorted(members):
            data = members[name]
            info = zipfile.ZipInfo(name, date_time=_ZIP_TIME)
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            # HDF5 is dense already: compressing it again costs time and saves nothing.
            info.compress_type = zipfile.ZIP_STORED if name.endswith((".h5", ".hdf5")) else zipfile.ZIP_DEFLATED
            if isinstance(data, bytes):
                archive.writestr(info, data)
            else:
                info.file_size = data.stat().st_size
                with builtins.open(data, "rb") as source, archive.open(info, "w", force_zip64=True) as sink:
                    shutil.copyfileobj(source, sink, _CHUNK)


__all__ = ["FOLDER_SUFFIX", "OpenedPackage", "ZIP_SUFFIX", "open", "package_kind", "write"]
