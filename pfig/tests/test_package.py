"""Writing and opening packages (pfig-format.md, section 2)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import stat
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pytest
import seriessource as ss
from conftest import PREVIEW, package, panel

import pfig


def figure_of(readings: ss.RecordingSpec, *referenced: ss.RecordingSpec) -> pfig.FigurePackage:
    artists = [pfig.Line(data="readings", y="a"), pfig.Scatter(data="readings", x="a", y="b", color_by="kind")]
    panels = [panel(*artists)]
    for spec in referenced:
        panels.append(panel(pfig.TimeSeries(data=spec.id, y="v"), id=spec.id, x=pfig.TimeAxis(share_group="t")))
    return package(*panels, datasets=[pfig.HeldDataset.of(readings)] + [pfig.ReferencedDataset.of(s)
                                                                         for s in referenced])


@pytest.fixture
def written(tmp_path, readings, clock):
    value = figure_of(readings, clock)
    path = pfig.write(tmp_path / "out" / "fig.pfig", value, {"readings": readings, "clock": clock},
                      preview_png=PREVIEW)
    return path, value


# --- writing and reading back ------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["fig.pfig", "fig.pfigf"])
def test_a_package_reads_back_as_written(tmp_path, readings, clock, name):
    value = figure_of(readings, clock)
    path = pfig.write(tmp_path / name, value, {"readings": readings, "clock": clock}, preview_png=PREVIEW)
    assert path == tmp_path / name
    with pfig.open(path) as opened:
        assert opened.path == path
        assert opened.package == value
        assert opened.preview_png == PREVIEW
        assert list(opened.held) == ["readings"]
        assert opened.held["readings"].data_sha256() == readings.data_sha256()
        opened.held["readings"].verify()                                # its values are the same
        pfig.check(opened.package, {**opened.held, "clock": clock})


def test_a_zip_holds_a_copy_of_each_file_under_datasets_id(written):
    path, _ = written
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        assert names == sorted(names)
        assert names[:2] == ["datasets/readings.ssrec", "datasets/readings/readings-2.npy"]
        assert set(names) >= {"spec.json", "preview.png", "datasets/readings/readings.csv"}
        assert all(name.startswith("datasets/readings") for name in names if name not in ("spec.json", "preview.png"))
        assert json.loads(archive.read("spec.json")) == json.loads(pfig.dumps(written[1]))
        saved = json.loads(archive.read("datasets/readings.ssrec"))
        assert "readings/readings.npy" in json.dumps(saved)                     # paths relative to the .ssrec


def test_a_zip_is_deterministic(tmp_path, readings, clock, written):
    path, value = written
    again = pfig.write(tmp_path / "elsewhere" / "fig.pfig", value, {"readings": readings, "clock": clock},
                       preview_png=PREVIEW)
    assert again.read_bytes() == path.read_bytes()
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            assert stat.S_IMODE(info.external_attr >> 16) == 0o644
            assert info.create_system == 3
            assert info.compress_type == zipfile.ZIP_DEFLATED


def test_hdf5_is_stored_and_the_rest_deflated(tmp_path):
    with h5py.File(tmp_path / "d.h5", "w") as f:
        f["v"] = np.arange(10.0)
    spec = ss.RecordingSpec(id="h", tables=[ss.Table("h", columns=[ss.Column("v", "double")],
                                                     parts=[ss.Part(arrays={"v": ss.Hdf5(tmp_path / "d.h5", "/v")})])])
    spec = spec.checked()
    path = pfig.write(tmp_path / "h.pfig", package(panel(pfig.Line(data="h", y="v")), datasets=[pfig.HeldDataset.of(spec)]),
                      {"h": spec}, preview_png=PREVIEW)
    with zipfile.ZipFile(path) as archive:
        kinds = {info.filename: info.compress_type for info in archive.infolist()}
    assert kinds["datasets/h/h.h5"] == zipfile.ZIP_STORED
    assert kinds["spec.json"] == zipfile.ZIP_DEFLATED
    with pfig.open(path) as opened:
        opened.held["h"].verify()


def test_a_folder_names_its_files_where_they_are(tmp_path, readings):
    value = figure_of(readings)
    path = pfig.write(tmp_path / "build" / "fig.pfigf", value, {"readings": readings}, preview_png=PREVIEW)
    entries = sorted(p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file())
    assert entries == ["datasets/readings.ssrec", "preview.png", "spec.json"]
    assert (path / "spec.json").read_bytes() == pfig.dumps(value)
    assert "../../../readings/a.npy" in (path / "datasets" / "readings.ssrec").read_text()
    with pfig.open(path) as opened:
        assert opened.held["readings"].files() == readings.files()


def test_a_folder_may_hold_its_own_files(tmp_path, readings):
    """A folder may also hold the files its recordings name, inside it."""
    path = pfig.write(tmp_path / "fig.pfigf", figure_of(readings), {"readings": readings}, preview_png=PREVIEW)
    (path / "datasets" / "readings.ssrec").unlink()
    ss.bundle(readings, path / "datasets", path / "datasets" / "readings.ssrec")
    pfig.open(path).close()


def test_a_folder_replaced_cannot_hold_the_files_its_recordings_read(tmp_path, readings):
    value = figure_of(readings)
    path = tmp_path / "fig.pfigf"
    pfig.write(path, value, {"readings": readings}, preview_png=PREVIEW)
    (path / "datasets" / "readings.ssrec").unlink()
    inside = ss.bundle(readings, path / "datasets", path / "datasets" / "readings.ssrec")
    with pytest.raises(pfig.PackageError, match="inside the package it would replace"):
        pfig.write(path, value, {"readings": inside}, preview_png=PREVIEW, overwrite=True)
    pfig.open(path).close()                                             # as it was


def test_remote_data_stays_remote(tmp_path, readings):
    spec = _remote(tmp_path)
    value = package(panel(pfig.Line(data="r", y="v")), datasets=[pfig.HeldDataset.of(spec)])
    path = pfig.write(tmp_path / "r.pfig", value, {"r": spec}, preview_png=PREVIEW)
    with zipfile.ZipFile(path) as archive:
        assert archive.namelist() == ["datasets/r.ssrec", "preview.png", "spec.json"]
        assert "https://example.org/v.npy" in archive.read("datasets/r.ssrec").decode()
    with pfig.open(path) as opened:
        assert opened.held["r"].urls() == spec.urls()
    mixed = ss.RecordingSpec(id="r", tables=[*spec.tables, dataclasses.replace(readings.tables[1], name="local")])
    with pytest.raises(pfig.PackageError, match="both downloads"):
        pfig.write(tmp_path / "m.pfig", package(panel(pfig.Line(data="r", y="v")),
                                                datasets=[pfig.HeldDataset.of(mixed)]),
                   {"r": mixed}, preview_png=PREVIEW)


def _remote(tmp_path: Path) -> ss.RecordingSpec:
    np.save(tmp_path / "v.npy", np.arange(5.0))
    local = ss.RecordingSpec(id="r", tables=[ss.Table("t", columns=[ss.Column("v", "double")], parts=[
        ss.Part(arrays={"v": ss.Npy(tmp_path / "v.npy")})])]).checked()
    data = (tmp_path / "v.npy").read_bytes()
    array = dataclasses.replace(local.tables[0].parts[0].arrays["v"],
                                file=ss.Url("https://example.org/v.npy", hashlib.sha256(data).hexdigest(), len(data)))
    part = dataclasses.replace(local.tables[0].parts[0], arrays={"v": array})
    return dataclasses.replace(local, tables=[dataclasses.replace(local.tables[0], parts=[part])])


def test_images_are_bundled(tmp_path, pictures):
    value = package(panel(pfig.Image(data="pictures", image="frame")), datasets=[pfig.HeldDataset.of(pictures)])
    path = pfig.write(tmp_path / "p.pfig", value, {"pictures": pictures}, preview_png=PREVIEW)
    with pfig.open(path) as opened:
        opened.held["pictures"].verify()


def test_close_removes_a_zips_scratch_folder(written):
    opened = pfig.open(written[0])
    scratch = Path(opened.held["readings"].files()[0]).parents[1]
    assert scratch.is_dir()
    opened.close()
    opened.close()
    assert not scratch.exists()
    with pfig.open(written[0].parent.parent / "out" / "fig.pfig") as again:
        folder = Path(again.held["readings"].files()[0]).parents[1]
    assert not folder.exists()


# --- writing: refusals ---------------------------------------------------------------------------


def test_write_takes_exactly_the_recordings_listed(tmp_path, readings, clock):
    value = figure_of(readings, clock)
    with pytest.raises(pfig.DataError, match="no recording 'clock'"):
        pfig.write(tmp_path / "f.pfig", value, {"readings": readings}, preview_png=PREVIEW)
    with pytest.raises(pfig.PackageError, match="'other' is given, and the package lists no dataset"):
        pfig.write(tmp_path / "f.pfig", value, {"readings": readings, "clock": clock, "other": clock},
                   preview_png=PREVIEW)
    assert not (tmp_path / "f.pfig").exists()


def test_write_checks_the_document_and_its_data(tmp_path, readings):
    value = figure_of(readings)
    stale = dataclasses.replace(value, datasets=[pfig.HeldDataset(id="readings", data_sha256="0" * 64)])
    with pytest.raises(pfig.DataError, match="stale"):
        pfig.write(tmp_path / "f.pfig", stale, {"readings": readings}, preview_png=PREVIEW)
    broken = dataclasses.replace(value, views=[])
    with pytest.raises(pfig.FormatError, match="views"):
        pfig.write(tmp_path / "f.pfig", broken, {"readings": readings}, preview_png=PREVIEW)


def test_write_needs_checked_recordings(tmp_path):
    np.save(tmp_path / "v.npy", np.arange(3.0))
    spec = ss.RecordingSpec(id="u", tables=[ss.Table("u", columns=[ss.Column("v", "double")], parts=[
        ss.Part(arrays={"v": ss.Npy(tmp_path / "v.npy")}, row_count=3)])])
    value = package(panel(pfig.Line(data="u", y="v")), datasets=[pfig.HeldDataset.of(spec)])
    for name in ("u.pfig", "u.pfigf"):
        with pytest.raises(pfig.PackageError, match="block checks"):
            pfig.write(tmp_path / name, value, {"u": spec}, preview_png=PREVIEW)


@pytest.mark.parametrize("preview", [b"", b"GIF89a", "a.png"])
def test_the_preview_is_a_png(tmp_path, readings, preview):
    with pytest.raises(pfig.PackageError, match="preview_png is the bytes of a PNG"):
        pfig.write(tmp_path / "f.pfig", figure_of(readings), {"readings": readings}, preview_png=preview)


@pytest.mark.parametrize("name", ["f.zip", "f", ".pfig", "f.pfig.json", "f.PFIG"])
def test_a_package_is_named_pfig_or_pfigf(tmp_path, readings, name):
    with pytest.raises(pfig.PackageError, match=r"\*\.pfig"):
        pfig.write(tmp_path / name, figure_of(readings), {"readings": readings}, preview_png=PREVIEW)
    with pytest.raises(pfig.PackageError, match=r"\*\.pfig"):
        pfig.open(tmp_path / name)


def test_a_write_replaces_only_when_asked_and_only_once_whole(tmp_path, readings, clock, written):
    path, value = written
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        pfig.write(path, value, {"readings": readings, "clock": clock}, preview_png=PREVIEW)
    os.unlink(readings.files()[0])                                      # the copy now fails its checks
    with pytest.raises(pfig.Error):
        pfig.write(path, figure_of(readings), {"readings": readings}, preview_png=PREVIEW, overwrite=True)
    assert path.read_bytes() == before
    assert sorted(p.name for p in path.parent.iterdir()) == ["fig.pfig"]     # nothing staged is left


def test_overwrite_replaces_a_folder_with_a_folder(tmp_path, readings):
    path = pfig.write(tmp_path / "f.pfigf", figure_of(readings), {"readings": readings}, preview_png=PREVIEW)
    (path / "old.txt").write_text("gone")
    pfig.write(path, figure_of(readings), {"readings": readings}, preview_png=PREVIEW, overwrite=True)
    assert not (path / "old.txt").exists()


# --- opening: refusals ------------------------------------------------------------------------------


def rezip(path: Path, change) -> Path:
    """`path` rewritten with `change(members)` applied to its {name: bytes}."""
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    change(members)
    path.unlink()
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


def test_a_zip_rewritten_by_another_tool_still_opens(written):
    pfig.open(rezip(written[0], lambda members: None)).close()


@pytest.mark.parametrize("change, said", [
    (lambda m: m.update({"notes.txt": b"hi"}), "'notes.txt' is not an entry of a figure package"),
    (lambda m: m.update({"datasets/other.ssrec": m["datasets/readings.ssrec"]}), "'datasets/other.ssrec' is not"),
    (lambda m: m.pop("preview.png"), "there is no preview.png"),
    (lambda m: m.update({"preview.png": b"GIF89a"}), "preview.png is not a PNG"),
    (lambda m: m.pop("spec.json"), "there is no spec.json"),
    (lambda m: m.pop("datasets/readings.ssrec"), "there is no datasets/readings.ssrec"),
    (lambda m: m.update({"spec.json": m["spec.json"].replace(b'"pfig": 3', b'"pfig": 2')}),
     "rebuild the package"),
    (lambda m: m.update({"spec.json": m["spec.json"].replace(b'"y": "a"', b'"y": null')}), "null is never a value"),
])
def test_what_a_zip_may_not_hold(written, change, said):
    path = rezip(written[0], change)
    with pytest.raises(pfig.Error, match=said):
        pfig.open(path)


def _ssrec(members: dict, change) -> None:
    value = json.loads(members["datasets/readings.ssrec"])
    change(value)
    members["datasets/readings.ssrec"] = json.dumps(value).encode()


def test_a_held_recording_is_the_one_listed(written):
    path = rezip(written[0], lambda m: _ssrec(m, lambda v: v.update(id="renamed")))
    with pytest.raises(pfig.DataError, match="the recording given for 'readings' is 'renamed'"):
        pfig.open(path)


def test_a_held_recording_has_the_data_listed(written):
    def drop_a_column(value):
        table = value["tables"][1]
        table["columns"].append({"name": "c2", "dtype": "double"})
        table["parts"][0]["arrays"]["c2"] = table["parts"][0]["arrays"]["c"]
    path = rezip(written[0], lambda m: _ssrec(m, drop_a_column))
    with pytest.raises(pfig.DataError, match="is not the data the figure was drawn from"):
        pfig.open(path)


def test_a_held_recording_is_checked(written):
    def unchecked(value):
        for part in value["tables"][1]["parts"]:
            for array in part["arrays"].values():
                array.pop("check", None)
    path = rezip(written[0], lambda m: _ssrec(m, unchecked))
    with pytest.raises(pfig.PackageError, match="datasets\\[0\\]|block checks"):
        pfig.open(path)


def test_a_zips_recording_names_no_file_outside_it(written, readings):
    outside = os.path.relpath(readings.files()[0], "/")

    def escape(value):
        value["tables"][0]["parts"][0]["arrays"]["a"]["file"]["path"] = "../../../../../../../../../" + outside
    path = rezip(written[0], lambda m: _ssrec(m, escape))
    with pytest.raises(pfig.PackageError, match="datasets\\[0\\]"):
        pfig.open(path)


def test_the_files_in_a_zip_are_checked_as_read(written):
    def corrupt(members):
        data = bytearray(members["datasets/readings/readings.npy"])
        data[-1] ^= 0xFF
        members["datasets/readings/readings.npy"] = bytes(data)
    path = rezip(written[0], corrupt)
    with pfig.open(path) as opened:                       # values are checked when read, not when opened
        with pytest.raises(ss.SourceChangedError):
            opened.held["readings"].verify()


@pytest.mark.parametrize("name", ["../x", "/x", "a/../b", "a\\b", "c:x", "a//b", "./x", ""])
def test_a_zip_entry_names_a_path_inside_the_package(tmp_path, written, name):
    path = written[0]
    with zipfile.ZipFile(path, "a") as archive:
        info = zipfile.ZipInfo("placeholder")
        info.filename = name
        archive.writestr(info, b"x")
    with pytest.raises(pfig.PackageError, match="is not a path inside the package"):
        pfig.open(path)


def test_a_zip_has_no_folder_or_link_entries_and_no_name_twice(written):
    path = written[0]
    original = path.read_bytes()
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr(zipfile.ZipInfo("datasets/"), b"")
    with pytest.raises(pfig.PackageError, match="folder entry"):
        pfig.open(path)
    path.write_bytes(original)
    with zipfile.ZipFile(path, "a") as archive:
        info = zipfile.ZipInfo("link")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(info, b"/etc/passwd")
    with pytest.raises(pfig.PackageError, match="link entry"):
        pfig.open(path)
    path.write_bytes(original)
    with pytest.warns(UserWarning), zipfile.ZipFile(path, "a") as archive:
        archive.writestr("spec.json", b"{}")
    with pytest.raises(pfig.PackageError, match="twice"):
        pfig.open(path)


def test_open_needs_a_zip_or_a_folder(tmp_path):
    (tmp_path / "a.pfig").write_text("not a zip")
    with pytest.raises(pfig.PackageError, match="not a zip"):
        pfig.open(tmp_path / "a.pfig")
    with pytest.raises(pfig.PackageError, match="not a zip"):
        pfig.open(tmp_path / "missing.pfig")
    (tmp_path / "b.pfig").mkdir()
    with pytest.raises(pfig.PackageError, match="not a zip"):
        pfig.open(tmp_path / "b.pfig")
    (tmp_path / "c.pfigf").write_text("")
    with pytest.raises(pfig.PackageError, match="not a folder"):
        pfig.open(tmp_path / "c.pfigf")


def test_what_a_folder_may_not_hold(tmp_path, readings):
    path = pfig.write(tmp_path / "f.pfigf", figure_of(readings), {"readings": readings}, preview_png=PREVIEW)
    (path / ".DS_Store").write_bytes(b"")
    with pytest.raises(pfig.PackageError, match="'.DS_Store' is not an entry"):
        pfig.open(path)
    (path / ".DS_Store").unlink()
    (path / "datasets" / "link").symlink_to(tmp_path)
    with pytest.raises(pfig.PackageError, match="'datasets/link' is not an entry"):
        pfig.open(path)
    (path / "datasets" / "link").unlink()
    (path / "empty").mkdir()                                          # an empty folder holds nothing
    pfig.open(path).close()


def test_a_folders_recording_may_name_only_checked_files_outside_it(tmp_path, readings):
    path = pfig.write(tmp_path / "f.pfigf", figure_of(readings), {"readings": readings}, preview_png=PREVIEW)
    saved = path / "datasets" / "readings.ssrec"
    value = json.loads(saved.read_text())
    value["tables"][1]["parts"][0]["arrays"]["c"].pop("check")
    saved.write_text(json.dumps(value))
    with pytest.raises(pfig.PackageError, match="datasets\\[0\\]"):
        pfig.open(path)


def test_open_checks_what_is_drawn_from_held_data(tmp_path, readings):
    path = pfig.write(tmp_path / "f.pfig", figure_of(readings), {"readings": readings}, preview_png=PREVIEW)
    rezip(path, lambda m: m.update({"spec.json": m["spec.json"].replace(b'"y": "b"', b'"y": "name"')}))
    with pytest.raises(pfig.DataError, match="column 'name' of dataset 'readings' is text"):
        pfig.open(path)


def test_a_failed_open_removes_its_scratch_folder(tmp_path, written, monkeypatch):
    made = []
    real = pfig.package.tempfile.TemporaryDirectory

    def recording(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]
    monkeypatch.setattr(pfig.package.tempfile, "TemporaryDirectory", recording)
    rezip(written[0], lambda m: m.update({"notes.txt": b""}))
    with pytest.raises(pfig.PackageError):
        pfig.open(written[0])
    assert made and not Path(made[0].name).exists()
    shutil.rmtree(tmp_path / "out")


# --- a map's GeoJSON files --------------------------------------------------------------------------

COAST = json.dumps({"type": "FeatureCollection", "features": [
    {"type": "Feature", "properties": None,
     "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}}]}).encode()


def map_of(readings: ss.RecordingSpec) -> pfig.FigurePackage:
    return package(datasets=[pfig.HeldDataset.of(readings)], map=pfig.Map(
        layers=[pfig.GeoJsonLayer(file="maps/coast.geojson", label="Coast", fill="#eeeeee", stroke="#888888",
                                  alpha=0.75)],
        points=[pfig.MapPoints(data="readings", longitude="a", latitude="b")]))


@pytest.mark.parametrize("name", ["fig.pfig", "fig.pfigf"])
def test_a_maps_geojson_files_are_entries_of_the_package(tmp_path, readings, name):
    path = pfig.write(tmp_path / name, map_of(readings), {"readings": readings}, preview_png=PREVIEW,
                      map_files={"maps/coast.geojson": COAST})
    with pfig.open(path) as opened:
        assert opened.map_files == {"maps/coast.geojson": COAST}
        assert opened.package == map_of(readings)


@pytest.mark.parametrize("map_files, said", [
    ({}, "the map draws maps/coast.geojson, and map_files does not give it"),
    ({"maps/coast.geojson": COAST, "maps/other.geojson": COAST}, "no layer of the map draws it"),
    ({"maps/coast.geojson": b"[1, 2]"}, "its top-level object's type is one of"),
    ({"maps/coast.geojson": b'{"type": "Feature", "x": NaN}'}, "holds NaN, which is not a JSON number"),
    ({"maps/coast.geojson": b'{"type": '}, "is not GeoJSON"),
    ({"maps/coast.geojson": b"\xef\xbb\xbf" + COAST}, "byte order mark"),
    ({"maps/coast.geojson": b'{"type": "Feature", "type": "Point"}'}, "type: is given twice"),
    ({"maps/coast.geojson": b'{"type": "Feature", "x": "\xff"}'}, "not UTF-8"),
    ({"maps/coast.geojson": b'{"type": "Feature", "x": Infinity}'}, "Infinity"),
    ({"maps/coast.geojson": "text"}, "given as bytes"),
])
def test_a_maps_geojson_files_are_given_and_checked(tmp_path, readings, map_files, said):
    with pytest.raises(pfig.PackageError, match=said):
        pfig.write(tmp_path / "fig.pfig", map_of(readings), {"readings": readings}, preview_png=PREVIEW,
                   map_files=map_files)
    assert not (tmp_path / "fig.pfig").exists()


def test_a_package_without_the_geojson_its_map_draws_is_refused(tmp_path, readings):
    path = pfig.write(tmp_path / "fig.pfig", map_of(readings), {"readings": readings}, preview_png=PREVIEW,
                      map_files={"maps/coast.geojson": COAST})
    rezip(path, lambda m: m.pop("maps/coast.geojson"))
    with pytest.raises(pfig.PackageError, match="there is no maps/coast.geojson, and the map draws it") as caught:
        pfig.open(path)
    assert caught.value.path == "figure.map.layers[0].file"
    rezip(path, lambda m: m.update({"maps/coast.geojson": b"{}"}))
    with pytest.raises(pfig.PackageError, match="not GeoJSON"):
        pfig.open(path)
    rezip(path, lambda m: m.update({"maps/coast.geojson": COAST, "maps/more.geojson": COAST}))
    with pytest.raises(pfig.PackageError, match="'maps/more.geojson' is not an entry of a figure package"):
        pfig.open(path)
