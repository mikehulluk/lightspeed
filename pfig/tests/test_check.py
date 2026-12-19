"""Checking a document against its recordings (pfig-format.md, section 13)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import seriessource as ss
from conftest import package, panel

import pfig
from pfig.check import check_held

C, T, X = pfig.ContinuousAxis, pfig.TimeAxis, pfig.DiscreteAxis
A0 = "figure.panels[0].artists[0]"


def of(*specs: ss.RecordingSpec, referenced: tuple[ss.RecordingSpec, ...] = ()) -> dict:
    return {"datasets": [pfig.HeldDataset.of(s) for s in specs] + [pfig.ReferencedDataset.of(s) for s in referenced]}


def bad(value: pfig.FigurePackage, recordings: dict, path: str, text: str = "") -> None:
    with pytest.raises(pfig.DataError) as caught:
        pfig.check(value, recordings)
    assert caught.value.path == path, str(caught.value)
    assert text in caught.value.text, str(caught.value)


def ok(value: pfig.FigurePackage, recordings: dict) -> None:
    pfig.check(value, recordings)


# --- the recordings ------------------------------------------------------------------------------


def test_each_dataset_has_its_recording(readings, clock):
    value = package(panel(pfig.Line(data="readings", y="a")), **of(readings, referenced=(clock,)))
    bad(value, {"readings": readings}, "datasets[1]", "no recording 'clock' was given")
    ok(value, {"readings": readings, "clock": clock, "unrelated": readings})    # others are ignored
    with pytest.raises(TypeError):
        pfig.check(value, {"readings": readings, "clock": "clock.ssrec"})


def test_a_recording_is_the_one_listed(readings, clock):
    value = package(panel(pfig.Line(data="readings", y="a")), **of(readings))
    bad(value, {"readings": clock}, "datasets[0]", "the recording given for 'readings' is 'clock'")
    stale = package(panel(pfig.Line(data="readings", y="a")),
                    datasets=[pfig.HeldDataset(id="readings", data_sha256="0" * 64)])
    bad(stale, {"readings": readings}, "datasets[0].dataSha256", "one of the two is stale")


def test_check_held_skips_what_is_drawn_from_referenced_recordings(readings, clock):
    value = package(panel(pfig.Line(data="readings", y="a")), panel(pfig.Line(data="clock", y="nothing"), id="q"),
                    **of(readings, referenced=(clock,)))
    check_held(value, {"readings": readings})
    bad(value, {"readings": readings, "clock": clock}, "figure.panels[1].artists[0].y", "has no column 'nothing'")


def test_check_checks_the_document_first(readings):
    with pytest.raises(pfig.FormatError):
        pfig.check(package(panel(pfig.Line(data="readings", y="a", color="C1")), **of(readings)),
                   {"readings": readings})


# --- columns -------------------------------------------------------------------------------------


@pytest.mark.parametrize("artist, path, said", [
    (pfig.Line(data="readings", y="nothing"), "y", "has no column 'nothing'"),
    (pfig.Scatter(data="readings", y="a", x="nothing"), "x", "has no column"),
    (pfig.Scatter(data="readings", y="a", color_by="nothing"), "colorBy", "has no column"),
    (pfig.Scatter(data="readings", y="a", size_by="nothing"), "sizeBy", "has no column"),
    (pfig.Line(data="readings", y="a", x="c"), "", "more than one table"),
    (pfig.Scatter(data="readings", y="c", color_by="a"), "", "table 'other' has 'c'; table 'main' has 'a'"),
])
def test_columns_are_of_one_table_of_the_dataset(readings, artist, path, said):
    bad(package(panel(artist), **of(readings)), {"readings": readings}, f"{A0}.{path}" if path else A0, said)


def test_an_image_is_not_a_column(pictures):
    bad(package(panel(pfig.Line(data="pictures", y="frame")), **of(pictures)), {"pictures": pictures}, f"{A0}.y",
        "is an image of dataset 'pictures', not a column")


def test_any_column_may_be_x(readings):
    ok(package(panel(pfig.Line(data="readings", x="a", y="b"), pfig.Scatter(data="readings", x="b", y="a"),
                     pfig.Stem(data="readings", x="count", y="a"), pfig.Line(data="readings", x="t", y="a"),
                     pfig.Line(data="readings", y="a")), **of(readings)), {"readings": readings})


@pytest.mark.parametrize("artist, x, y, path, said", [
    (pfig.Line(data="readings", y="name"), C(), C(), "y", "is text, and a continuous axis places numbers"),
    (pfig.Line(data="readings", y="kind"), C(), C(), "y", "goes on a discrete axis"),
    (pfig.Line(data="readings", y="when"), C(), C(), "y", "goes on a time axis"),
    (pfig.Scatter(data="readings", x="a", y="b"), T(), C(), "x", "a time axis places moments and days"),
    (pfig.Scatter(data="readings", x="when", y="b"), C(), C(), "x", "it goes on a time axis"),
    (pfig.Scatter(data="readings", x="name", y="b"), T(), C(), "x", "goes on a discrete axis"),
    (pfig.Scatter(data="readings", y="a", size_by="name"), C(), C(), "sizeBy", "a size is a number"),
    (pfig.Scatter(data="readings", y="a", size_by="flag"), C(), C(), "sizeBy", "a size is a number"),
    (pfig.Scatter(data="readings", y="a", color_by="when"), C(), C(), "colorBy", "by numbers, text or categories"),
    (pfig.Scatter(data="readings", y="a", color_by="kind", colorbar=True), C(), C(), "colorbar", "no colour bar"),
    (pfig.Scatter(data="readings", y="a", color_by="name", color_label="L"), C(), C(), "colorLabel", "no colour bar"),
])
def test_what_each_axis_places(readings, artist, x, y, path, said):
    bad(package(panel(artist, x=x, y=y), **of(readings)), {"readings": readings}, f"{A0}.{path}", said)


def test_a_discrete_axis_places_any_column(readings):
    ok(package(panel(pfig.Scatter(data="readings", x="name", y="kind"), pfig.Line(data="readings", x="when", y="a"),
                     pfig.Line(data="readings", y="flag"), x=X(), y=X()), **of(readings)), {"readings": readings})
    ok(package(panel(pfig.Scatter(data="readings", y="a", color_by="kind"),
                     pfig.Scatter(data="readings", y="a", color_by="count", color_label="Count"),
                     pfig.Scatter(data="readings", y="a", size_by="count"),
                     pfig.Scatter(data="readings", y="flag", x="count")), **of(readings)), {"readings": readings})


def test_an_artist_without_x_is_drawn_against_the_tables_x(readings, clock):
    # Elapsed time and row numbers are numbers: on a continuous axis, never a time axis.
    bad(package(panel(pfig.Line(data="readings", y="a"), x=T()), **of(readings)), {"readings": readings}, A0,
        "x column 't' is elapsed s")
    bad(package(panel(pfig.TimeSeries(data="readings", y="a"), x=T()), **of(readings)), {"readings": readings}, A0,
        "elapsed s")
    bad(package(panel(pfig.Line(data="readings", y="c"), x=T()), **of(readings)), {"readings": readings}, A0,
        "has no x column")
    bad(package(panel(pfig.Line(data="clock", y="v")), **of(clock)), {"clock": clock}, A0,
        "x column 'time' of moments or days (utc): draw it on a time axis")
    ok(package(panel(pfig.Line(data="clock", y="v"), pfig.TimeSeries(data="clock", y="v"), x=T()), **of(clock)),
       {"clock": clock})
    ok(package(panel(pfig.Line(data="readings", y="c"), pfig.TimeSeries(data="readings", y="a")), **of(readings)),
       {"readings": readings})
    ok(package(panel(pfig.Line(data="clock", y="v"), x=X()), **of(clock)), {"clock": clock})


def test_line_scatter_and_stem_read_at_most_a_million_rows(tmp_path: Path):
    np.save(tmp_path / "v.npy", np.zeros(pfig.MAX_ARTIST_ROWS + 1, dtype=np.float32))
    big = ss.RecordingSpec(id="big", tables=[ss.Table("big", columns=[ss.Column("v", "double")],
                                                      parts=[ss.Part(arrays={"v": ss.Npy(tmp_path / "v.npy")})])])
    big = big.checked()
    for artist in (pfig.Line(data="big", y="v"), pfig.Scatter(data="big", y="v"), pfig.Stem(data="big", y="v")):
        bad(package(panel(artist), **of(big)), {"big": big}, A0, "reads at most 1,000,000; draw it with a timeSeries")
    ok(package(panel(pfig.TimeSeries(data="big", y="v")), **of(big)), {"big": big})


def test_rows_must_be_known(tmp_path: Path):
    np.save(tmp_path / "v.npy", np.zeros(3))
    unchecked = ss.RecordingSpec(id="u", tables=[ss.Table("u", columns=[ss.Column("v", "double")],
                                                          parts=[ss.Part(arrays={"v": ss.Npy(tmp_path / "v.npy")})])])
    bad(package(panel(pfig.Line(data="u", y="v")), **of(unchecked)), {"u": unchecked}, A0, "no rowCount")


# --- images --------------------------------------------------------------------------------------


def image(name: str, **fields) -> pfig.Image:
    return pfig.Image(data="pictures", image=name, **fields)


@pytest.mark.parametrize("artist, x, y, path, said", [
    (image("nothing"), C(), C(), "image", "has no image 'nothing'"),
    (image("frame"), T(), C(), "", "column axis is number, which goes on a continuous axis, and the panel's x axis "
                                   "is time"),
    (image("spectrum"), C(), C(), "", "column axis is utc, which goes on a time axis"),
    (image("spectrum"), T(), T(), "", "row axis is number, which goes on a continuous axis"),
    (image("land"), C(), C(), "colormap", "a category image: its colormap is tab10"),
    (image("land", colormap="viridis"), C(), C(), "colormap", "tab10"),
    (image("many", colormap="tab10"), C(), C(), "colormap", "21 categories, more than tab10 has colours (10)"),
    (image("many", colormap="tab20"), C(), C(), "colormap", "more than tab20 has colours (20)"),
    (image("land", colormap="tab10", vmin=0), C(), C(), "vmin", "no vmin or vmax"),
    (image("land", colormap="tab10", vmax=3), C(), C(), "vmax", "no vmin or vmax"),
    (image("land", colormap="tab10", scale="log", vmin=1), C(), C(), "vmin", "no vmin"),
    (image("frame", colormap="tab20"), C(), C(), "colormap", "colours a category image"),
    (image("mixed", aspect="equal"), C(), C(), "aspect", "rows are in mm, its columns in s"),
    (image("spectrum", aspect="equal"), T(), C(), "aspect", "its columns moments"),
    (image("land", colormap="tab10", aspect="equal"), C(), C(), "", ""),
])
def test_image_rules(pictures, artist, x, y, path, said):
    value = package(panel(artist, x=x, y=y), **of(pictures))
    if not said:
        ok(value, {"pictures": pictures})       # positions on both axes: one unit, none
        return
    bad(value, {"pictures": pictures}, f"{A0}.{path}" if path else A0, said)


def test_an_image_artist_names_an_image_not_a_column(readings):
    bad(package(panel(pfig.Image(data="readings", image="a")), **of(readings)), {"readings": readings},
        f"{A0}.image", "is a column of dataset 'readings', not an image")


def test_images_that_follow_the_rules(pictures):
    ok(package(panel(image("frame", aspect="equal", colormap="gray_r", vmin=0.01, vmax=1, scale="log"),
                     image("land", colormap="tab10"), image("land", colormap="tab20"), image("mixed"),
                     y=C(inverted=True)),
               panel(image("spectrum", colormap="magma"), id="q", x=T(share_group="t")), **of(pictures)),
       {"pictures": pictures})


def test_an_image_has_at_most_16777216_cells(tmp_path: Path):
    path = tmp_path / "big.raw"
    with open(path, "wb") as handle:
        handle.truncate(4097 * 4096)
    big = ss.RecordingSpec(id="big", images=[ss.Image("big", ss.Array2D.raw(path, dtype="|u1", shape=(4097, 4096)),
                                                      dtype="natural")])
    bad(package(panel(pfig.Image(data="big", image="big")), **of(big)), {"big": big}, A0,
        "4,097 × 4,096 = 16,781,312 cells, more than 16,777,216")
    exact = ss.RecordingSpec(id="big", images=[ss.Image("big", ss.Array2D.raw(path, dtype="|u1", shape=(4096, 4096)),
                                                        dtype="natural")])
    ok(package(panel(pfig.Image(data="big", image="big")), **of(exact)), {"big": exact})


# --- tables and maps ---------------------------------------------------------------------------------


@pytest.mark.parametrize("table, path, said", [
    (pfig.Table(data="readings"), "", "has 2 tables: name the one shown"),
    (pfig.Table(data="readings", table="nothing"), "table", "has no table 'nothing'"),
    (pfig.Table(data="readings", table="main", columns=["a", "c"]), "columns[1]", "'c' is not a column of table "
                                                                                 "'main'"),
    (pfig.Table(data="readings", table="other", column_formats=[pfig.ColumnFormat(column="a")]),
     "columnFormats[0].column", "not a column of table 'other'"),
])
def test_table_checks(readings, table, path, said):
    bad(package(table=table, **of(readings)), {"readings": readings},
        "figure.table" + (f".{path}" if path else ""), said)


def test_a_table_of_a_recording_of_one_table_need_not_name_it(readings, clock):
    ok(package(table=pfig.Table(data="clock", columns=["v"]), **of(readings, clock)),
       {"readings": readings, "clock": clock})
    ok(package(table=pfig.Table(data="readings", table="other"), **of(readings, clock)),
       {"readings": readings, "clock": clock})


@pytest.mark.parametrize("points, path, said", [
    (pfig.MapPoints(data="readings", longitude="a", latitude="c"), "", "more than one table"),
    (pfig.MapPoints(data="readings", longitude="name", latitude="a"), "longitude", "a map places and sizes numbers"),
    (pfig.MapPoints(data="readings", longitude="a", latitude="when"), "latitude", "numbers"),
    (pfig.MapPoints(data="readings", longitude="a", latitude="b", size_by="kind"), "sizeBy", "numbers"),
    (pfig.MapPoints(data="readings", longitude="a", latitude="b", color_by="x"), "colorBy", "has no column 'x'"),
])
def test_map_checks(readings, points, path, said):
    bad(package(map=pfig.Map(points=[points]), **of(readings)), {"readings": readings},
        "figure.map.points[0]" + (f".{path}" if path else ""), said)


def test_map_points_may_be_coloured_by_any_column(readings):
    ok(package(map=pfig.Map(points=[pfig.MapPoints(data="readings", longitude="a", latitude="b", color_by="name",
                                                   size_by="count")]), **of(readings)), {"readings": readings})
