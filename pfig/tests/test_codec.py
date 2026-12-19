"""loads and dumps: closed reading, canonical writing (pfig-format.md, sections 1 and 3)."""

from __future__ import annotations

import json
from typing import Any, Iterator

import pytest
from conftest import DOCUMENTS, document, loads, refused

import pfig


def objects(value: Any, path: str = "") -> Iterator[tuple[str, dict]]:
    """(JSON path, object) for every object in `value`, the document first."""
    if isinstance(value, dict):
        yield path, value
        for key, item in value.items():
            yield from objects(item, f"{path}.{key}" if path else key)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from objects(item, f"{path}[{index}]")


def at(value: Any, path: str) -> Any:
    """The object at `path` in `value`."""
    for found, obj in objects(value):
        if found == path:
            return obj
    raise KeyError(path)


EVERY_OBJECT = [(doc.name, path) for doc in DOCUMENTS for path, _ in objects(document(doc.name))]
EVERY_FIELD = [(doc.name, path, key) for doc in DOCUMENTS for path, obj in objects(document(doc.name))
               for key in obj if key not in ("kind", "pfig")]


@pytest.mark.parametrize("name", [doc.name for doc in DOCUMENTS])
def test_every_example_reads_and_writes_back_the_same_json(name):
    value = document(name)
    package = loads(value)
    assert json.loads(pfig.dumps(package)) == value
    assert pfig.loads(pfig.dumps(package)) == package


@pytest.mark.parametrize("name, path", EVERY_OBJECT)
def test_an_unknown_field_is_refused_at_every_level(name, path):
    value = document(name)
    at(value, path)["bogus"] = 1
    refused(value, f"{path}.bogus" if path else "bogus", "is not a field")


@pytest.mark.parametrize("name, path, key", EVERY_FIELD)
def test_null_is_refused_in_every_field(name, path, key):
    value = document(name)
    at(value, path)[key] = None
    refused(value, f"{path}.{key}" if path else key, "null is never a value")


@pytest.mark.parametrize("name, path, key", EVERY_FIELD)
def test_a_field_left_out_is_its_default_or_refused_as_missing(name, path, key):
    value = document(name)
    del at(value, path)[key]
    where = f"{path}.{key}" if path else key
    try:
        package = loads(value)
    except pfig.FormatError as error:
        # Required, or another rule now broken (a parameter no longer used).
        assert error.path == where and "missing" in error.text or error.path != where, str(error)
    else:
        assert json.loads(pfig.dumps(package)) == value     # left out, not filled in


@pytest.mark.parametrize("name, path", [(n, p) for n, p in EVERY_OBJECT if "kind" in at(document(n), p) and p])
def test_an_unknown_kind_is_refused_everywhere(name, path):
    value = document(name)
    at(value, path)["kind"] = "bogus"
    refused(value, f"{path}.kind", "'bogus' is not one of")


@pytest.mark.parametrize("name, path", [(n, p) for n, p in EVERY_OBJECT if "kind" in at(document(n), p) and p])
def test_a_kind_left_out_is_refused(name, path):
    value = document(name)
    del at(value, path)["kind"]
    refused(value, path, "it has no 'kind'")


def test_the_document_kind_is_checked():
    value = document("02-phase-plot.spec.json")
    value["kind"] = "figure"
    refused(value, "kind", "'figure' is not one of 'figurePackage'")


@pytest.mark.parametrize("version", [2, 4, "3", 3.0, True, [3]])
def test_any_other_version_is_refused_first(version):
    value = {"pfig": version, "nothing": "else"}
    error = refused(value, "pfig", "rebuild the package")
    assert "made by another version of pfig" in error.text


def test_a_document_without_a_version_is_refused():
    refused({"kind": "figurePackage"}, "", "has no 'pfig'")
    with pytest.raises(pfig.FormatError, match="has no"):
        pfig.loads("[]")


@pytest.mark.parametrize("text, said", [
    ('{"pfig": 3, "pfig": 3}', "given twice"),
    ('{"pfig": NaN}', "holds NaN, which is not a JSON number"),
    ('{"pfig": Infinity}', "holds Infinity, which is not a JSON number"),
    ('{"pfig": 3', "not JSON"),
    ("", "not JSON"),
])
def test_text_that_is_not_json_this_format_reads_is_refused(text, said):
    with pytest.raises(pfig.FormatError, match=said):
        pfig.loads(text)


def test_bytes_must_be_utf8_without_a_byte_order_mark():
    good = pfig.dumps(loads(document("02-phase-plot.spec.json")))
    with pytest.raises(pfig.FormatError, match="not UTF-8"):
        pfig.loads(good.replace(b"Prey", b"Pr\xffy"))
    with pytest.raises(pfig.FormatError, match="byte order mark"):
        pfig.loads(b"\xef\xbb\xbf" + good)
    with pytest.raises(TypeError):
        pfig.loads(1)  # type: ignore[arg-type]


@pytest.mark.parametrize("path, key, value, said", [
    ("figure", "title", 3, "must be text"),
    ("figure", "title", "", "must be not empty"),
    ("figure", "panels", {}, "must be a list"),
    ("figure.panels[0]", "legend", "yes", "must be true or false"),
    ("figure.panels[0]", "height", True, "must be a number"),
    ("figure.panels[0]", "height", "2", "must be a number"),
    ("figure.panels[0]", "x", [], "must be an object of kind"),
    ("figure.panels[0].artists[0]", "y", ["a"], "must be text"),
    ("figure.panels[0].artists[0]", "lineWidth", 2**53, "outside ±(2^53 − 1)"),
    ("figure.panels[0].decorations[0]", "start", [1, 2, 3], "must be a list of 2"),
    ("figure", "size", 1, "must be an object"),
    ("figure", "id", "-plot", "must be an id"),
    ("datasets[0]", "dataSha256", "AB" * 32, "64 lowercase hex"),
])
def test_values_of_the_wrong_type_are_refused(path, key, value, said):
    doc = document("02-phase-plot.spec.json")
    at(doc, path)[key] = value
    refused(doc, f"{path}.{key}", said)


def test_an_element_of_a_list_is_named_by_its_index():
    doc = document("02-phase-plot.spec.json")
    doc["figure"]["panels"][0]["decorations"][0]["start"] = [1, "2"]
    refused(doc, "figure.panels[0].decorations[0].start[1]", "must be a number")


def test_a_number_too_large_for_a_float_is_refused():
    text = json.dumps(document("02-phase-plot.spec.json")).replace('"size": 12', '"size": 1e400')
    with pytest.raises(pfig.FormatError) as caught:
        pfig.loads(text)
    assert caught.value.path == "figure.panels[0].artists[1].size"
    assert "not a finite number" in caught.value.text


def test_integers_are_integers():
    doc = document("04-parameters.spec.json")
    doc["parameters"][1]["max"] = 2.0
    refused(doc, "parameters[1].max", "must be an integer")
    doc = document("04-parameters.spec.json")
    doc["parameters"][1]["max"] = -(2**53)
    refused(doc, "parameters[1].max", "outside")


# --- writing ------------------------------------------------------------------------------


def test_dumps_is_canonical():
    package = loads(document("01-time-series.spec.json"))
    data = pfig.dumps(package)
    assert data == pfig.dumps(package)
    assert data == pfig.dumps(pfig.loads(data))
    assert data.endswith(b"}\n") and not data.endswith(b"\n\n")
    text = data.decode()
    assert text == json.dumps(json.loads(text), sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    assert "°C" in text                                  # UTF-8, not escaped
    assert '"pfig": 3' in text


def test_only_fields_that_were_set_are_written():
    package = pfig.FigurePackage(
        figure=pfig.Figure(id="f", title="T", panels=[pfig.Panel(id="p", x=pfig.ContinuousAxis(),
                                                                 y=pfig.ContinuousAxis())]),
        views=[pfig.View(id="f")])
    assert json.loads(pfig.dumps(package)) == {
        "pfig": 3, "kind": "figurePackage", "datasets": [], "parameters": [],
        "figure": {"id": "f", "title": "T", "panels": [{"id": "p", "x": {"kind": "continuous"},
                                                       "y": {"kind": "continuous"}, "artists": []}],
                   "forms": []},
        "views": [{"id": "f", "actions": []}]}


def test_an_optional_list_given_empty_is_left_out():
    doc = document("02-phase-plot.spec.json")
    doc["figure"]["panels"][0]["decorations"] = []
    assert "decorations" not in json.loads(pfig.dumps(loads(doc)))["figure"]["panels"][0]


def test_a_whole_number_is_written_as_an_integer():
    doc = document("02-phase-plot.spec.json")
    doc["figure"]["panels"][0]["decorations"][0]["start"] = [0.1, 1e-300]
    doc["figure"]["panels"][0]["height"] = 2
    text = pfig.dumps(loads(doc)).decode()
    assert "1e-300" in text and '"height": 2,' in text
    doc["figure"]["panels"][0]["height"] = 2.0
    assert pfig.dumps(loads(doc)).decode() == text  # 2.0 and 2 are one number, so the same bytes


def test_lists_given_are_kept_as_tuples():
    axis = pfig.DiscreteAxis(categories=["a", "b"])
    assert axis.categories == ("a", "b")
    assert axis == pfig.DiscreteAxis(categories=("a", "b"))


def test_dumps_takes_a_package():
    with pytest.raises(TypeError):
        pfig.dumps({"kind": "figurePackage"})  # type: ignore[arg-type]
