"""Shared fixtures: the examples' documents, small recordings, and packages over them."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import seriessource as ss

import figo

EXAMPLES = Path(__file__).parent.parent / "examples"
DOCUMENTS = sorted(EXAMPLES.glob("*.spec.json"))
PREVIEW = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108000000003a7e9b55"
                        "0000000a49444154789c63f80f0001010100b138f6140000000049454e44ae426082")


def document(name: str) -> dict:
    """An example's document as JSON data, a fresh copy."""
    return copy.deepcopy(json.loads((EXAMPLES / name).read_bytes()))


def loads(value: dict) -> figo.FigurePackage:
    return figo.loads(json.dumps(value))


def refused(value: dict, path: str, text: str = "") -> figo.FormatError:
    """`value` is refused by loads, with the error at `path` holding `text`."""
    with pytest.raises(figo.FormatError) as caught:
        loads(value)
    assert caught.value.path == path, str(caught.value)
    assert text in caught.value.text, str(caught.value)
    return caught.value


def npy(folder: Path, name: str, values: np.ndarray) -> ss.Npy:
    np.save(folder / f"{name}.npy", values)
    return ss.Npy(folder / f"{name}.npy")


@pytest.fixture
def readings(tmp_path: Path) -> ss.RecordingSpec:
    """A recording of one table over elapsed time (x `t`, seconds), with
    number, text, category, boolean and datetime columns, and a second
    table `other`."""
    n = 50
    folder = tmp_path / "readings"
    folder.mkdir()
    rng = np.random.default_rng(0)
    main = ss.Table("main", x="t", columns=[
        ss.Column("t", "double", unit="s"), ss.Column("a", "double"), ss.Column("b", "double"),
        ss.Column("count", "integer"), ss.Column("name", "text"),
        ss.Column("kind", "category", categories={0: "low", 1: "high"}),
        ss.Column("flag", "boolean"), ss.Column("when", "datetime"),
    ], parts=[ss.Part(arrays={
        "t": ss.Range("0", "0.5"), "a": npy(folder, "a", rng.random(n)), "b": npy(folder, "b", rng.random(n)),
        "count": npy(folder, "count", np.arange(n, dtype=np.int64)),
        "name": ss.Csv(_csv(folder, n), "name"),
        "kind": npy(folder, "kind", (np.arange(n) % 2).astype(np.int64)),
        "flag": npy(folder, "flag", np.arange(n) % 2 == 0),
        "when": npy(folder, "when", np.arange(n, dtype=np.int64) * 10**9),
    })])
    other = ss.Table("other", columns=[ss.Column("c", "double")],
                     parts=[ss.Part(arrays={"c": npy(folder, "c", rng.random(5))})])
    return ss.RecordingSpec(id="readings", tables=[main, other]).checked()


def _csv(folder: Path, n: int) -> Path:
    path = folder / "names.csv"
    path.write_text("name\n" + "".join(f"n{i}\n" for i in range(n)))
    return path


@pytest.fixture
def clock(tmp_path: Path) -> ss.RecordingSpec:
    """A recording over UTC time: x `time` (a datetime range), and `v`."""
    folder = tmp_path / "clock"
    folder.mkdir()
    return ss.RecordingSpec(id="clock", tables=[ss.Table("clock", x="time", columns=[
        ss.Column("time", "datetime"), ss.Column("v", "double")],
        parts=[ss.Part(arrays={"time": ss.Range("2026-12-18T09:00:00Z", "1 s"),
                               "v": npy(folder, "v", np.arange(20.0))})])]).checked()


@pytest.fixture
def pictures(tmp_path: Path) -> ss.RecordingSpec:
    """A recording of images: `frame` (mm by mm), `land` (3 categories),
    `many` (21 categories), `spectrum` (time across, Hz up), `mixed` (rows
    in mm, columns in s)."""
    folder = tmp_path / "pictures"
    folder.mkdir()
    rng = np.random.default_rng(1)

    def array(name: str, values: np.ndarray) -> ss.Array2D:
        np.save(folder / f"{name}.npy", values)
        return ss.Array2D.npy(folder / f"{name}.npy")

    mm = ss.ImageAxis("y", unit="mm", centres=ss.Range("0.5", "1"))
    return ss.RecordingSpec(id="pictures", images=[
        ss.Image("frame", array("frame", rng.random((4, 6))), unit="V",
                 row_axis=mm, column_axis=ss.ImageAxis("x", unit="mm", centres=ss.Range("0.5", "1"))),
        ss.Image("land", array("land", rng.integers(0, 3, (4, 6))), dtype="category",
                 categories={0: "water", 1: "field", 2: "wood"}),
        ss.Image("many", array("many", rng.integers(0, 21, (4, 6))), dtype="category",
                 categories={i: f"c{i}" for i in range(21)}),
        ss.Image("spectrum", array("spectrum", rng.random((4, 6))),
                 row_axis=ss.ImageAxis("f", unit="Hz", centres=ss.Range("10", "10")),
                 column_axis=ss.ImageAxis("time", centres=ss.Range("2026-12-18T09:00:00Z", "1 s"))),
        ss.Image("mixed", array("mixed", rng.random((4, 6))),
                 row_axis=mm, column_axis=ss.ImageAxis("t", unit="s", centres=ss.Range("0", "1"))),
    ]).checked()


def package(*panels: figo.Panel, datasets=(), parameters=(), table=None, map=None, forms=(), views=None
            ) -> figo.FigurePackage:
    """A package of one figure, `fig`, holding `panels`, `table` or `map`."""
    return figo.FigurePackage(
        datasets=datasets, parameters=parameters,
        figure=figo.Figure(id="fig", title="A figure", panels=panels, table=table, map=map, forms=forms),
        views=views if views is not None else [figo.View(id="fig")])


def panel(*artists, x=None, y=None, **fields) -> figo.Panel:
    return figo.Panel(id=fields.pop("id", "p"), x=x or figo.ContinuousAxis(), y=y or figo.ContinuousAxis(),
                      artists=artists, **fields)
