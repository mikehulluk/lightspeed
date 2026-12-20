"""Checking a document against its recordings (figo-format.md, section 13)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import seriessource as ss
from conftest import package, panel

import figo
from figo.check import _check

C, T, X = figo.ContinuousAxis, figo.TimeAxis, figo.DiscreteAxis
A0 = "figure.panels[0].artists[0]"


def of(*specs: ss.RecordingSpec, referenced: tuple[ss.RecordingSpec, ...] = ()) -> dict:
    return {"datasets": [figo.HeldDataset.of(s) for s in specs] + [figo.ReferencedDataset.of(s) for s in referenced]}


def bad(value: figo.FigurePackage, recordings: list, path: str, text: str = "") -> None:
    with pytest.raises(figo.DataError) as caught:
        figo.check(value, recordings)
    assert caught.value.path == path, str(caught.value)
    assert text in caught.value.text, str(caught.value)


def ok(value: figo.FigurePackage, recordings: list) -> None:
    figo.check(value, recordings)


# --- the recordings ------------------------------------------------------------------------------


def test_each_dataset_has_its_recording(readings, clock, pictures):
    value = package(panel(figo.Line(data="readings", y="a")), **of(readings, referenced=(clock,)))
    bad(value, [readings], "datasets[1]", "no recording 'clock' was given")
    ok(value, [readings, clock, pictures])    # others are ignored
    with pytest.raises(TypeError, match="not of str"):
        figo.check(value, [readings, "clock.ssrec"])
    with pytest.raises(TypeError, match="not dict"):
        figo.check(value, {"readings": readings, "clock": clock})
    with pytest.raises(ValueError, match="two recordings of id 'clock'"):
        figo.check(value, [readings, clock, clock])


def test_a_recording_is_the_one_listed(readings, clock):
    value = package(panel(figo.Line(data="readings", y="a")), **of(readings))
    stale = package(panel(figo.Line(data="readings", y="a")),
                    datasets=[figo.HeldDataset(id="readings", data_sha256="0" * 64)])
    bad(stale, [readings], "datasets[0].dataSha256", "one of the two is stale")


def test_check_held_skips_what_is_drawn_from_referenced_recordings(readings, clock):
    value = package(panel(figo.Line(data="readings", y="a")), panel(figo.Line(data="clock", y="nothing"), id="q"),
                    **of(readings, referenced=(clock,)))
    _check(value, {"readings": readings}, partial=True)
    bad(value, [readings, clock], "figure.panels[1].artists[0].y", "has no column 'nothing'")


def test_check_checks_the_document_first(readings):
    with pytest.raises(figo.FormatError):
        figo.check(package(panel(figo.Line(data="readings", y="a", color="C1")), **of(readings)),
                   [readings])


# --- columns -------------------------------------------------------------------------------------


@pytest.mark.parametrize("artist, path, said", [
    (figo.Line(data="readings", y="nothing"), "y", "has no column 'nothing'"),
    (figo.Scatter(data="readings", y="a", x="nothing"), "x", "has no column"),
    (figo.Scatter(data="readings", y="a", color_by="nothing"), "colorBy", "has no column"),
    (figo.Scatter(data="readings", y="a", size_by="nothing"), "sizeBy", "has no column"),
    (figo.Line(data="readings", y="a", x="c"), "", "more than one table"),
    (figo.Scatter(data="readings", y="c", color_by="a"), "", "table 'other' has 'c'; table 'main' has 'a'"),
])
def test_columns_are_of_one_table_of_the_dataset(readings, artist, path, said):
    bad(package(panel(artist), **of(readings)), [readings], f"{A0}.{path}" if path else A0, said)


def test_an_image_is_not_a_column(pictures):
    bad(package(panel(figo.Line(data="pictures", y="frame")), **of(pictures)), [pictures], f"{A0}.y",
        "is an image of dataset 'pictures', not a column")


def test_any_column_may_be_x(readings):
    ok(package(panel(figo.Line(data="readings", x="a", y="b"), figo.Scatter(data="readings", x="b", y="a"),
                     figo.Stem(data="readings", x="count", y="a"), figo.Line(data="readings", x="t", y="a"),
                     figo.Line(data="readings", y="a")), **of(readings)), [readings])


@pytest.mark.parametrize("artist, x, y, path, said", [
    (figo.Line(data="readings", y="name"), C(), C(), "y", "is text, and a continuous axis places numbers"),
    (figo.Line(data="readings", y="kind"), C(), C(), "y", "goes on a discrete axis"),
    (figo.Line(data="readings", y="when"), C(), C(), "y", "goes on a time axis"),
    (figo.Scatter(data="readings", x="a", y="b"), T(), C(), "x", "a time axis places moments and days"),
    (figo.Scatter(data="readings", x="when", y="b"), C(), C(), "x", "it goes on a time axis"),
    (figo.Scatter(data="readings", x="name", y="b"), T(), C(), "x", "goes on a discrete axis"),
    (figo.Scatter(data="readings", y="a", size_by="name"), C(), C(), "sizeBy", "a size is a number"),
    (figo.Scatter(data="readings", y="a", size_by="flag"), C(), C(), "sizeBy", "a size is a number"),
    (figo.Scatter(data="readings", y="a", color_by="when"), C(), C(), "colorBy", "by numbers, text or categories"),
    (figo.Scatter(data="readings", y="a", color_by="kind", colorbar=True), C(), C(), "colorbar", "no colour bar"),
    (figo.Scatter(data="readings", y="a", color_by="name", color_label="L"), C(), C(), "colorLabel", "no colour bar"),
])
def test_what_each_axis_places(readings, artist, x, y, path, said):
    bad(package(panel(artist, x=x, y=y), **of(readings)), [readings], f"{A0}.{path}", said)


def test_a_discrete_axis_places_any_column(readings):
    ok(package(panel(figo.Scatter(data="readings", x="name", y="kind"), figo.Line(data="readings", x="when", y="a"),
                     figo.Line(data="readings", y="flag"), x=X(), y=X()), **of(readings)), [readings])
    ok(package(panel(figo.Scatter(data="readings", y="a", color_by="kind"),
                     figo.Scatter(data="readings", y="a", color_by="count", color_label="Count"),
                     figo.Scatter(data="readings", y="a", size_by="count"),
                     figo.Scatter(data="readings", y="flag", x="count")), **of(readings)), [readings])


def test_an_artist_without_x_is_drawn_against_the_tables_x(readings, clock):
    # Elapsed time and row numbers are numbers: on a continuous axis, never a time axis.
    bad(package(panel(figo.Line(data="readings", y="a"), x=T()), **of(readings)), [readings], A0,
        "x column 't' is elapsed s")
    bad(package(panel(figo.TimeSeries(data="readings", y="a"), x=T()), **of(readings)), [readings], A0,
        "elapsed s")
    bad(package(panel(figo.Line(data="readings", y="c"), x=T()), **of(readings)), [readings], A0,
        "has no x column")
    bad(package(panel(figo.Line(data="clock", y="v")), **of(clock)), [clock], A0,
        "x column 'time' of moments or days (utc): draw it on a time axis")
    ok(package(panel(figo.Line(data="clock", y="v"), figo.TimeSeries(data="clock", y="v"), x=T()), **of(clock)),
       [clock])
    ok(package(panel(figo.Line(data="readings", y="c"), figo.TimeSeries(data="readings", y="a")), **of(readings)),
       [readings])
    ok(package(panel(figo.Line(data="clock", y="v"), x=X()), **of(clock)), [clock])


def test_line_scatter_and_stem_read_at_most_a_million_rows(tmp_path: Path):
    np.save(tmp_path / "v.npy", np.zeros(figo.MAX_ARTIST_ROWS + 1, dtype=np.float32))
    big = ss.RecordingSpec(id="big", tables=[ss.Table("big", columns=[ss.Column("v", "double")],
                                                      parts=[ss.Part(arrays={"v": ss.Npy(tmp_path / "v.npy")})])])
    big = big.checked()
    for artist in (figo.Line(data="big", y="v"), figo.Scatter(data="big", y="v"), figo.Stem(data="big", y="v")):
        bad(package(panel(artist), **of(big)), [big], A0, "reads at most 1,000,000; draw it with a timeSeries")
    ok(package(panel(figo.TimeSeries(data="big", y="v")), **of(big)), [big])


def test_rows_must_be_known(tmp_path: Path):
    np.save(tmp_path / "v.npy", np.zeros(3))
    unchecked = ss.RecordingSpec(id="u", tables=[ss.Table("u", columns=[ss.Column("v", "double")],
                                                          parts=[ss.Part(arrays={"v": ss.Npy(tmp_path / "v.npy")})])])
    bad(package(panel(figo.Line(data="u", y="v")), **of(unchecked)), [unchecked], A0, "no rowCount")


# --- images --------------------------------------------------------------------------------------


def image(name: str, **fields) -> figo.Image:
    return figo.Image(data="pictures", image=name, **fields)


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
        ok(value, [pictures])       # positions on both axes: one unit, none
        return
    bad(value, [pictures], f"{A0}.{path}" if path else A0, said)


def test_an_image_artist_names_an_image_not_a_column(readings):
    bad(package(panel(figo.Image(data="readings", image="a")), **of(readings)), [readings],
        f"{A0}.image", "is a column of dataset 'readings', not an image")


def test_images_that_follow_the_rules(pictures):
    ok(package(panel(image("frame", aspect="equal", colormap="gray_r", vmin=0.01, vmax=1, scale="log"),
                     image("land", colormap="tab10"), image("land", colormap="tab20"), image("mixed"),
                     y=C(inverted=True)),
               panel(image("spectrum", colormap="magma"), id="q", x=T(share_group="t")), **of(pictures)),
       [pictures])


def test_an_image_has_at_most_16777216_cells(tmp_path: Path):
    path = tmp_path / "big.raw"
    with open(path, "wb") as handle:
        handle.truncate(4097 * 4096)
    big = ss.RecordingSpec(id="big", images=[ss.Image("big", ss.Array2D.raw(path, dtype="|u1", shape=(4097, 4096)),
                                                      dtype="natural")])
    bad(package(panel(figo.Image(data="big", image="big")), **of(big)), [big], A0,
        "4,097 × 4,096 = 16,781,312 cells, more than 16,777,216")
    exact = ss.RecordingSpec(id="big", images=[ss.Image("big", ss.Array2D.raw(path, dtype="|u1", shape=(4096, 4096)),
                                                        dtype="natural")])
    ok(package(panel(figo.Image(data="big", image="big")), **of(exact)), [exact])


# --- tables and maps ---------------------------------------------------------------------------------


@pytest.mark.parametrize("table, path, said", [
    (figo.Table(data="readings"), "", "has 2 tables: name the one shown"),
    (figo.Table(data="readings", table="nothing"), "table", "has no table 'nothing'"),
    (figo.Table(data="readings", table="main", columns=["a", "c"]), "columns[1]", "'c' is not a column of table "
                                                                                 "'main'"),
    (figo.Table(data="readings", table="other", column_formats=[figo.ColumnFormat(column="a")]),
     "columnFormats[0].column", "not a column of table 'other'"),
])
def test_table_checks(readings, table, path, said):
    bad(package(table=table, **of(readings)), [readings],
        "figure.table" + (f".{path}" if path else ""), said)


def test_a_table_of_a_recording_of_one_table_need_not_name_it(readings, clock):
    ok(package(table=figo.Table(data="clock", columns=["v"]), **of(readings, clock)),
       [readings, clock])
    ok(package(table=figo.Table(data="readings", table="other"), **of(readings, clock)),
       [readings, clock])


@pytest.mark.parametrize("points, path, said", [
    (figo.MapPoints(data="readings", longitude="a", latitude="c"), "", "more than one table"),
    (figo.MapPoints(data="readings", longitude="name", latitude="a"), "longitude", "a map places and sizes numbers"),
    (figo.MapPoints(data="readings", longitude="a", latitude="when"), "latitude", "numbers"),
    (figo.MapPoints(data="readings", longitude="a", latitude="b", size_by="kind"), "sizeBy", "numbers"),
    (figo.MapPoints(data="readings", longitude="a", latitude="b", color_by="x"), "colorBy", "has no column 'x'"),
])
def test_map_checks(readings, points, path, said):
    bad(package(map=figo.Map(points=[points]), **of(readings)), [readings],
        "figure.map.points[0]" + (f".{path}" if path else ""), said)


def test_map_points_may_be_coloured_by_any_column(readings):
    ok(package(map=figo.Map(points=[figo.MapPoints(data="readings", longitude="a", latitude="b", color_by="name",
                                                   size_by="count")]), **of(readings)), [readings])
