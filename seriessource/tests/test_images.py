"""Level 2, images: ss.Image, ss.ImageAxis, recording.images and out.image
(doc/seriessource.md, sections 18.2 and 18.3)."""

import json
import os

import h5py
import numpy as np
import pytest
from PIL import Image as PILImage

import seriessource as ss
from seriessource.colors import CSS_COLORS


@pytest.fixture
def files(tmp_path):
    """A 4 × 5 map, its row edges and column centres, and a table's data."""
    np.save(tmp_path / "map.npy", np.arange(20.0).reshape(4, 5))
    np.save(tmp_path / "row_edges.npy", np.array([0.0, 1.0, 3.0, 6.0, 10.0]))
    np.save(tmp_path / "column_centres.npy", np.array([5.0, 4.0, 3.0, 2.0, 1.0]))
    np.save(tmp_path / "t.npy", np.arange(10.0))
    return tmp_path


def _map(files, **fields):
    return ss.Image("map", ss.Array2D.npy(files / "map.npy"), **fields)


def _spec(files, *images, tables=()):
    return ss.RecordingSpec("survey", tables=tables, images=list(images))


def _table(files, name="t", column="v"):
    return ss.Table(name, columns=[ss.Column(column, "double")], parts=[ss.Part({column: ss.Npy(files / "t.npy")})])


# --- specs -----------------------------------------------------------------------


def test_a_recording_of_only_images(files):
    spec = _spec(files, _map(files))
    assert spec.tables == () and spec.images["map"].name == "map" and spec.images["map"] is spec.images[0]
    with pytest.raises(ss.SpecError, match="at least one table or image"):
        ss.RecordingSpec("empty")
    with pytest.raises(KeyError):
        spec.images["nothing"]


def test_names_are_unique_across_tables_columns_and_images(files):
    for table in (_table(files, name="map"), _table(files, column="map")):
        with pytest.raises(ss.SpecError, match="unique among the recording's table, column and image names"):
            _spec(files, _map(files), tables=[table])
    with pytest.raises(ss.SpecError, match="unique"):
        _spec(files, _map(files), _map(files))
    _spec(files, _map(files), tables=[_table(files)])


def test_image_refusals(files):
    values = ss.Array2D.npy(files / "map.npy")
    for make, text in (
            (lambda: ss.Image("", values), "has a name"),
            (lambda: ss.Image("m", ss.Npy(files / "t.npy")), "values is an ss.Array2D"),
            (lambda: ss.Image("m", values, dtype="text"), "dtype is one of double, integer, natural, boolean, category"),
            (lambda: ss.Image("m", values, dtype="datetime"), "dtype is one of"),
            (lambda: ss.Image("m", values, dtype="category"), "give its categories"),
            (lambda: ss.Image("m", values, categories={0: "a"}), "dtype is category"),
            (lambda: ss.Image("m", values, dtype="category", categories={0: "a", 1: "a"}), "two categories"),
            (lambda: ss.Image("m", values, unit=3), "unit is text"),
            (lambda: ss.Image("m", values, row_axis="y"), "row_axis is an ss.ImageAxis"),
            (lambda: ss.Image("m", values, row_axis=ss.ImageAxis(centres=np.arange(4.0))),
             "only out.image takes"),
            (lambda: ss.Image("m", ss.Array2D.npy(files / "map.npy", shape=(4, 5)),
                              row_axis=ss.ImageAxis(edges=ss.Npy(files / "row_edges.npy", rows=(0, 4)))),
             "rowAxis edges has 4 values: 4 rows need 5 edges"),
            (lambda: ss.RecordingSpec("r", images=[ss.Image("m", ss.Array2D.npy(ss.FilePattern("{dir}/x.npy")))]),
             "file pattern"),
    ):
        with pytest.raises(ss.SpecError, match=text):
            make()


def test_axis_refusals(files):
    stored = ss.Npy(files / "row_edges.npy")
    for make, text in (
            (lambda: ss.ImageAxis(centres=ss.Range("0", "1"), edges=stored), "centres or edges, not both"),
            (lambda: ss.ImageAxis(edges=ss.Range("0", "1")), "a range is centres"),
            (lambda: ss.ImageAxis(centres=ss.Range("0", "0")), "step is not 0"),
            (lambda: ss.ImageAxis(centres=ss.Range("0", "1", start_row=3)), "no startRow"),
            (lambda: ss.ImageAxis(centres=ss.Range("2026-12-18T09:00:00Z", "-1 s")), "a datetime axis steps up"),
            (lambda: ss.ImageAxis(centres=ss.Range("2026-12-18T09:00:00Z", "1 s"), dtype="double"),
             "starts at a moment"),
            (lambda: ss.ImageAxis(centres=ss.Range("0", "1"), dtype="datetime"), "starts at a moment"),
            (lambda: ss.ImageAxis(centres=ss.Range("2024-01", "1 month")), "number"),
            (lambda: ss.ImageAxis(dtype="date"), "double or datetime"),
            (lambda: ss.ImageAxis(centres=ss.Csv(files / "x.csv", column="a")), "ss.Hdf5, ss.Npy, ss.Raw"),
            (lambda: ss.ImageAxis(centres="0 to 1"), "ss.Range or a 1-D array"),
            (lambda: ss.ImageAxis(edges=ss.Range("0", "1")), "half a step in"),
            (lambda: ss.ImageAxis(centres=ss.Npy(files / "t.npy", unit="s", origin="1970-01-01T00:00:00Z"),
                                  dtype="double"), "they are moments"),
            (lambda: ss.ImageAxis(centres=np.array([[1.0]])), "1-D array"),
            (lambda: ss.ImageAxis(centres=np.array([1, 2])), "float32 or float64"),
            (lambda: ss.ImageAxis(centres=np.array([1.0, np.nan])), "NaN or infinity"),
            (lambda: ss.ImageAxis(centres=np.array([1.0, 2.0, 2.0])), "strictly"),
            (lambda: ss.ImageAxis(centres=np.array(["2026-01-02", "2026-01-01"], dtype="datetime64[ns]")),
             "increase strictly"),
            (lambda: ss.ImageAxis(5), "name is text"),
    ):
        with pytest.raises(ss.SpecError, match=text):
            make()
    # A datetime axis from counted numbers; stored arrays that step down.
    assert ss.ImageAxis(centres=ss.Npy(files / "t.npy", unit="s", origin="1970-01-01T00:00:00Z")).dtype == "datetime"
    assert ss.ImageAxis(centres=ss.Range("2026-12-18T09:00:00Z", "20.48 ms")).dtype == "datetime"
    assert ss.ImageAxis(centres=ss.Range("29.95", "-0.1")).dtype == "double"


# --- reading ---------------------------------------------------------------------


def test_reading_an_image_and_its_axes(files):
    image = _map(files, unit="m", row_axis=ss.ImageAxis("depth", unit="m", edges=ss.Npy(files / "row_edges.npy")),
                 column_axis=ss.ImageAxis("x", centres=ss.Npy(files / "column_centres.npy")))
    with _spec(files, image).open() as recording:
        reader = recording.images["map"]
        assert reader.shape == (4, 5) and reader.dtype == np.float64 and reader.image is image
        np.testing.assert_array_equal(reader.read(rows=slice(1, 3), columns=slice(-2, None)), [[8, 9], [13, 14]])
        np.testing.assert_array_equal(reader.row_axis.edges(), [0, 1, 3, 6, 10])
        np.testing.assert_array_equal(reader.row_axis.centres(), [0.5, 2, 4.5, 8])
        np.testing.assert_array_equal(reader.column_axis.centres(), [5, 4, 3, 2, 1])
        np.testing.assert_array_equal(reader.column_axis.edges(), [5.5, 4.5, 3.5, 2.5, 1.5, 0.5])
        assert reader.row_axis.range is None and reader.row_axis.axis.name == "depth"
    with pytest.raises(ss.Error, match="closed"):
        reader.read()


def test_positions_and_ranges(files):
    image = _map(files, row_axis=ss.ImageAxis(centres=ss.Range("1/3", "-1/3")))
    with _spec(files, image).open() as recording:
        reader = recording.images["map"]
        np.testing.assert_array_equal(reader.column_axis.centres(), [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(reader.column_axis.edges(), [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5])
        np.testing.assert_array_equal(reader.row_axis.centres(), [1 / 3, 0, -1 / 3, -2 / 3])
        np.testing.assert_array_equal(reader.row_axis.edges(), [0.5, 1 / 6, -1 / 6, -0.5, -5 / 6])
        from fractions import Fraction

        assert (reader.row_axis.range.start, reader.row_axis.range.step) == (Fraction(1, 3), Fraction(-1, 3))


def test_datetime_axes(files):
    start = np.datetime64("2026-12-18T09:00:00", "ns")
    np.save(files / "times.npy", (start + np.array([0, 10, 30, 60, 100], dtype="timedelta64[s]")).view(np.int64))
    image = _map(files, row_axis=ss.ImageAxis("t", centres=ss.Range("2026-12-18T09:00:00.5Z", "1 s")),
                 column_axis=ss.ImageAxis("u", dtype="datetime", centres=ss.Npy(files / "times.npy")))
    with _spec(files, image).open() as recording:
        reader = recording.images["map"]
        assert reader.row_axis.centres()[0] == np.datetime64("2026-12-18T09:00:00.5")
        assert reader.row_axis.edges()[0] == np.datetime64("2026-12-18T09:00:00")
        edges = reader.column_axis.edges()
        assert edges.dtype == np.dtype("datetime64[ns]") and len(edges) == 6
        assert edges[0] == start - np.timedelta64(5, "s") and edges[1] == start + np.timedelta64(5, "s")
        assert edges[-1] == start + np.timedelta64(120, "s")


def test_stored_coordinates_checked_when_read(files):
    np.save(files / "flat.npy", np.array([1.0, 1.0, 2.0, 3.0, 4.0]))
    np.save(files / "nan.npy", np.array([1.0, np.nan, 2.0, 3.0, 4.0]))
    np.save(files / "ints.npy", np.arange(5))
    np.save(files / "one.npy", np.array([1.0]))
    for name, text in (("flat", "increase strictly or decrease strictly"), ("nan", "NaN or infinity"),
                       ("t", "columnAxis centres has 10 values: 5 columns need 5 centres"),
                       ("ints", "double column cannot be read from")):
        image = _map(files, column_axis=ss.ImageAxis(centres=ss.Npy(files / f"{name}.npy")))
        with _spec(files, image).open() as recording:
            with pytest.raises(ss.SourceChangedError, match=text) as caught:
                recording.images["map"].column_axis.centres()
            assert caught.value.array == image.column_axis.centres
    np.save(files / "dot.npy", np.array([[7.0]]))
    one = ss.Image("dot", ss.Array2D.npy(files / "dot.npy"), row_axis=ss.ImageAxis(centres=ss.Npy(files / "one.npy")))
    with ss.RecordingSpec("dot", images=[one]).open() as recording:
        assert recording.images["dot"].row_axis.centres().tolist() == [1.0]
        with pytest.raises(ValueError, match="store edges"):
            recording.images["dot"].row_axis.edges()


def test_types_and_categories(files):
    np.save(files / "codes.npy", np.array([[0, 1], [2, 5]], dtype=np.uint8))
    land = ss.Image("land", ss.Array2D.npy(files / "codes.npy"), dtype="category",
                    categories={0: "water", 1: "field", 2: "wood"})
    with ss.RecordingSpec("r", images=[land]).open() as recording:
        reader = recording.images["land"]
        assert reader.dtype == np.int64
        assert reader.read(rows=slice(0, 1)).tolist() == [[0, 1]]
        with pytest.raises(ss.SourceChangedError, match="row 1, column 1: category code 5 is not one of its categories"):
            reader.read()
        with pytest.raises(ss.SourceChangedError, match="row 1, column 1"):
            reader.read(rows=slice(1, 2), columns=slice(1, 2))
    with pytest.raises(ss.SourceChangedError, match="double column cannot be read from"):
        ss.RecordingSpec("r", images=[ss.Image("land", ss.Array2D.npy(files / "codes.npy"))]).checked()


# --- checks, identity, JSON ------------------------------------------------------


def _full(files):
    return _map(files, unit="m", label="Height", description="a map",
                row_axis=ss.ImageAxis("depth", unit="m", edges=ss.Npy(files / "row_edges.npy")),
                column_axis=ss.ImageAxis("time", centres=ss.Range("2026-12-18T09:00:00Z", "1 s")))


def test_checked_verify_and_signing(files):
    spec = _spec(files, _full(files), tables=[_table(files)])
    with pytest.raises(ss.SpecError, match="has none; use spec.checked"):
        spec.verify()
    with pytest.raises(ss.SpecError, match="image 'map', values has none"):
        _spec(files, _full(files)).signing_digest()
    checked = spec.checked()
    image = checked.images["map"]
    assert image.values.shape == (4, 5) and image.values.check is not None
    assert image.row_axis.edges.check is not None and image.row_axis.edges.rows == (0, 5)
    seen = []
    checked.verify(progress=lambda done, total: seen.append((done, total)))
    assert seen[-1] == (10 + 20 + 5, 10 + 20 + 5)
    assert len(checked.signing_digest()) == 32
    np.save(files / "map.npy", np.arange(20.0).reshape(4, 5) + 1)
    with pytest.raises(ss.SourceChangedError, match="is not what its check says"):
        checked.verify()


def test_checked_refuses_axes_of_the_wrong_length(files):
    image = _map(files, row_axis=ss.ImageAxis(edges=ss.Npy(files / "t.npy")))
    with pytest.raises(ss.SourceChangedError, match="rowAxis edges has 10 values: 4 rows need 5 edges"):
        _spec(files, image).checked()


def test_identity(files, tmp_path):
    a = _spec(files, _full(files)).checked()
    relabelled = _spec(files, ss.Image("map", a.images[0].values, unit="km", label="Other",
                                       row_axis=ss.ImageAxis("other", edges=a.images[0].row_axis.edges),
                                       column_axis=ss.ImageAxis(centres=ss.Range("2026-12-18T09:00:00.000Z", "1000 ms"))))
    assert relabelled.data_sha256() == a.data_sha256()  # names, units and labels stay out; ranges compare exactly
    moved = tmp_path / "moved"
    moved.mkdir()
    for name in ("map.npy", "row_edges.npy"):
        os.replace(files / name, moved / name)
    elsewhere = a.relocated({files / "map.npy": moved / "map.npy", files / "row_edges.npy": moved / "row_edges.npy"})
    assert elsewhere.data_sha256() == a.data_sha256() and elsewhere.content_sha256() == a.content_sha256()
    assert elsewhere.files() == [str(moved / "map.npy"), str(moved / "row_edges.npy")]
    other = _spec(files, ss.Image("map", a.images[0].values, row_axis=a.images[0].row_axis,
                                  column_axis=ss.ImageAxis(centres=ss.Range("2026-12-18T09:00:01Z", "1 s"))))
    assert other.data_sha256() != a.data_sha256()
    renamed = _spec(files, ss.Image("height", a.images[0].values, row_axis=a.images[0].row_axis,
                                    column_axis=a.images[0].column_axis))
    assert renamed.data_sha256() != a.data_sha256()
    no_images = ss.RecordingSpec("r", tables=[_table(files)])
    assert "images" not in no_images._identity_json() and "images" not in no_images.to_json()


def test_json_save_and_load(files):
    np.save(files / "codes.npy", np.arange(20).reshape(4, 5))
    spec = _spec(files, _full(files), ss.Image("dots", ss.Array2D.npy(files / "codes.npy"), dtype="category",
                                               categories={i: f"c{i}" for i in range(20)}),
                 tables=[_table(files)]).checked()
    path = files / "survey.ssrec"
    spec.save(path)
    obj = json.loads(path.read_text())
    entry = obj["images"][0]
    assert entry["values"]["file"] == {"kind": "path", "path": "map.npy"} and entry["values"]["shape"] == [4, 5]
    assert entry["columnAxis"] == {"name": "time", "dtype": "datetime",
                                   "centres": {"kind": "range", "start": "2026-12-18T09:00:00Z", "step": "1 s"}}
    assert entry["rowAxis"]["edges"]["kind"] == "npy"
    assert "rowAxis" not in obj["images"][1] and obj["images"][1]["categories"][0] == {"code": 0, "label": "c0"}
    loaded = ss.load(path)
    assert loaded == spec and loaded.data_sha256() == spec.data_sha256()
    content = spec._content_json()
    assert "file" not in content["images"][0]["values"] and "file" not in content["images"][0]["rowAxis"]["edges"]
    with pytest.raises(ss.SpecError, match="has no field 'frames'"):
        ss.RecordingSpec.from_json({**obj, "images": [{**entry, "frames": 3}]}, base=files)
    with pytest.raises(ss.SpecError, match="leads out"):
        bad = {**entry, "values": {"kind": "npy", "file": {"kind": "path", "path": "../map.npy"}}}
        ss.RecordingSpec.from_json({**obj, "images": [bad]}, base=files, confine=True)
    only = {"seriessource": 1, "kind": "recording", "id": "r", "images": [entry]}
    assert ss.RecordingSpec.from_json(only, base=files).tables == ()


def test_after_keeps_unchanged_images_and_refuses_changed_ones(files):
    previous = _spec(files, _full(files), tables=[_table(files)]).checked()
    np.save(files / "t.npy", np.arange(12.0))  # two rows added
    now = _spec(files, _full(files), tables=[_table(files)]).checked()
    rest = now.after(previous)
    assert rest.images == now.images
    with rest.open() as recording:
        assert next(recording.tables["t"].parts()).row_count == 2
    np.save(files / "map.npy", np.arange(20.0).reshape(4, 5) * 2)
    changed = _spec(files, _full(files), tables=[_table(files)]).checked()
    with pytest.raises(ss.SourceRewrittenError, match="image 'map' is not what it was"):
        changed.after(previous)
    with pytest.raises(ss.SourceRewrittenError, match="is new since previous"):
        ss.RecordingSpec("survey", tables=previous.tables,
                         images=[*previous.images, ss.Image("more", previous.images[0].values)]).after(previous)
    with pytest.raises(ss.SourceRewrittenError, match="of previous is gone"):
        ss.RecordingSpec("survey", tables=[_table(files)]).checked().after(previous)


def test_bundle_copies_images_whole(files, tmp_path):
    with h5py.File(files / "maps.h5", "w") as f:
        f["power"] = np.arange(30.0).reshape(5, 6)
        f["edges"] = np.arange(7.0)
        f["unused"] = np.zeros(3)
    (files / "frame.bin").write_bytes(b"head" + np.arange(6, dtype="<u2").tobytes() + b"tail")
    PILImage.fromarray(np.arange(12, dtype=np.uint8).reshape(3, 4)).save(files / "photo.png")
    spec = ss.RecordingSpec("b", images=[
        _full(files),
        ss.Image("power", ss.Array2D.hdf5(files / "maps.h5", "power"),
                 column_axis=ss.ImageAxis(edges=ss.Hdf5(files / "maps.h5", "edges"))),
        ss.Image("frame", ss.Array2D.raw(files / "frame.bin", "<u2", (2, 3), offset=4), dtype="natural"),
        ss.Image("photo", ss.Array2D.image(files / "photo.png"), dtype="natural"),
    ]).checked()
    bundled = ss.bundle(spec, tmp_path / "bundle", tmp_path / "bundle" / "b.ssrec")
    assert bundled.data_sha256() == spec.data_sha256()
    with h5py.File(tmp_path / "bundle" / "maps.h5") as f:
        assert sorted(f) == ["edges", "power"]
    assert os.path.getsize(tmp_path / "bundle" / "frame.bin") == 4 + 12
    with ss.load(tmp_path / "bundle" / "b.ssrec").open() as recording:
        assert recording.images["photo"].read().tolist() == np.arange(12).reshape(3, 4).tolist()
        np.testing.assert_array_equal(recording.images["power"].column_axis.edges(), np.arange(7.0))
    with pytest.raises(ss.SpecError, match="a bundle copies what its block checks cover: image 'map', values"):
        ss.bundle(_spec(files, _full(files)), tmp_path / "other", tmp_path / "other" / "b.ssrec")


def test_a_templates_file_holding_images_is_refused(tmp_path):
    with ss.RecordingWriter(tmp_path / "run" / "run-000000.h5") as out:
        out.table("t", columns=[ss.Column("time", "double"), ss.Column("v", "double")], step="1", start="0")
        out.write("t", {"v": np.arange(3.0)})
        out.image("map", np.zeros((2, 2)))
    template = ss.RecordingSpecTemplate(files=ss.Glob(str(tmp_path / "run" / "run-*.h5")), parts_from_files=True,
                                        updates="append", id="run",
                                        tables=[ss.TableTemplate("t", columns=[ss.Column("time", "double"),
                                                                       ss.Column("v", "double")], x="time")])
    with pytest.raises(ss.SpecError, match="holds images .map.: a template makes tables only"):
        template.scan()


# --- writing ---------------------------------------------------------------------


def test_out_image_round_trip(tmp_path):
    rng = np.random.default_rng(4)
    heights = rng.random((300, 400))
    floats = rng.random((3, 4)).astype(np.float32)
    times = np.datetime64("2026-12-18T09:00:00", "ns") + np.arange(5) * np.timedelta64(1, "s")
    with ss.RecordingWriter(tmp_path / "map.h5", hdf5=ss.Hdf5Options(compression="gzip")) as out:
        out.table("t", columns=[ss.Column("time", "double"), ss.Column("v", "double")], step="1", start="0")
        out.write("t", {"v": np.arange(4.0)})
        out.image("height", heights, unit="m", label="Height",
                  row_axis=ss.ImageAxis("north", unit="m", centres=ss.Range("29.95", "-0.1")),
                  column_axis=ss.ImageAxis("east", unit="m", edges=np.linspace(0, 40, 401)))
        out.image("small", floats, column_axis=ss.ImageAxis(edges=times))
        out.image("flags", np.array([[True, False]]), dtype="boolean")
        out.image("counts", np.array([[1, 2], [3, 4]], dtype=np.int16), dtype="natural")
        out.image("whole", np.array([[1, 2]]), dtype="double")
    spec = out.spec
    assert [i.name for i in spec.images] == ["height", "small", "flags", "counts", "whole"]
    assert spec.images["height"].values.check is not None and spec.images["height"].values.dataset == "/height/values"
    loaded = ss.load(tmp_path / "map.h5")
    assert loaded.data_sha256() == spec.data_sha256()
    loaded.verify()
    with loaded.open() as recording:
        np.testing.assert_array_equal(recording.images["height"].read(), heights)
        np.testing.assert_array_equal(recording.images["height"].column_axis.edges(), np.linspace(0, 40, 401))
        small = recording.images["small"]
        assert small.read().dtype == np.float64 and small.column_axis.dtype == "datetime"
        np.testing.assert_array_equal(small.column_axis.edges(), times)
        assert recording.images["flags"].read().tolist() == [[1, 0]]
        assert recording.images["counts"].read().dtype == np.int64
        assert recording.images["whole"].read().tolist() == [[1.0, 2.0]]
    with h5py.File(tmp_path / "map.h5") as f:
        assert f["small/values"].dtype == np.float32  # a double image is stored as given
        assert f["height/columnAxis"].shape == (401,) and f["counts/values"].dtype == np.int64


def test_out_image_refusals(tmp_path):
    def write(*args, path="w.h5", table=None, **kwargs):
        with ss.RecordingWriter(tmp_path / path) as out:
            if table:
                out.table(table, columns=[ss.Column("v", "double")])
            out.image(*args, **kwargs)
    for args, kwargs, text in (
            (("c", np.zeros((2, 2), dtype=np.int64)), {}, "holds int64: give dtype="),
            (("c", np.zeros((2, 2), dtype=bool)), {}, "holds bool: give dtype="),
            (("c", np.ma.masked_array(np.zeros((2, 2)), mask=[[1, 0], [0, 0]])), {}, "fill it with NaN"),
            (("c", np.zeros(4)), {}, "a 2-D array, not 1-D"),
            (("c", np.zeros((0, 4))), {}, "at least one cell"),
            (("c", np.array([[1, -2]])), {"dtype": "natural"}, "row 0, column 1: -2 is not a whole number from 0"),
            (("c", np.array([[0, 7]])), {"dtype": "category", "categories": {0: "a"}}, "row 0, column 1: 7 is not one"),
            (("c", np.array([[np.nan, 1.0]])), {"dtype": "integer"}, "row 0, column 0 has no value"),
            (("c", np.zeros((2, 2))), {"dtype": "text"}, "dtype is one of"),
            (("c/d", np.zeros((2, 2))), {}, "cannot name an image's HDF5 group"),
            (("seriessource.json", np.zeros((2, 2))), {}, "cannot name"),
            (("c", np.zeros((2, 3))), {"row_axis": ss.ImageAxis(edges=np.arange(4.0))}, "rowAxis edges has 4 values"),
            (("c", np.zeros((2, 3))), {"column_axis": ss.ImageAxis(centres=np.arange(4.0))},
             "columnAxis centres has 4 values: 3 columns need 3"),
            (("c", np.zeros((2, 2))), {"row_axis": "north"}, "row_axis is an ss.ImageAxis"),
            (("t", np.zeros((2, 2))), {"table": "t"}, "a table or column is already called 't'"),
            (("v", np.zeros((2, 2))), {"table": "t"}, "already called 'v'"),
    ):
        with pytest.raises((ValueError, TypeError), match=text):
            write(*args, **kwargs)
        assert not os.path.exists(tmp_path / "w.h5")
    with pytest.raises(ValueError, match="an image is written to one HDF5 file"):
        write("c", np.zeros((2, 2)), path="w.csv")
    with pytest.raises(ValueError, match="an image is written to one HDF5 file"):
        with ss.RecordingWriter(tmp_path / "rolled", rollover=ss.EveryRows(10), format="hdf5") as out:
            out.image("c", np.zeros((2, 2)))
    with pytest.raises(ValueError, match="written once"):
        with ss.RecordingWriter(tmp_path / "twice.h5") as out:
            out.image("c", np.zeros((2, 2)))
            out.image("c", np.zeros((2, 2)))
    with pytest.raises(ValueError, match="an image is already called 'c'"):
        with ss.RecordingWriter(tmp_path / "late.h5") as out:
            out.image("c", np.zeros((2, 2)))
            out.table("c", columns=[ss.Column("v", "double")])
    assert not os.path.exists(tmp_path / "twice.h5") and not os.path.exists(tmp_path / "late.h5")


def test_axis_kind():
    assert ss.axis_kind(ss.ImageAxis()) == "number"
    assert ss.axis_kind(ss.ImageAxis(unit="ms", centres=ss.Range("0", "1"))) == "elapsed ms"
    assert ss.axis_kind(ss.ImageAxis(centres=ss.Range("2026-12-18T09:00:00Z", "1 s"))) == "utc"
    assert ss.axis_kind(ss.ImageAxis(unit="Hz")) == "number"
    assert ss.axis_kind(ss.Table("t", columns=[ss.Column("time", "datetime")], x="time")) == "utc"
    with pytest.raises(TypeError, match="ss.Table or an ss.ImageAxis"):
        ss.axis_kind("time")


def test_is_color():
    assert ss.is_color("#a0B1c2") and ss.is_color("#a0b1c2ff") and ss.is_color("DarkOrange")
    assert all(ss.is_color(name) for name in CSS_COLORS) and len(CSS_COLORS) == 148
    for bad in ("#abc", "#a0b1c2f", "rgb(1,2,3)", "notacolour", "", None, 3):
        assert not ss.is_color(bad)
