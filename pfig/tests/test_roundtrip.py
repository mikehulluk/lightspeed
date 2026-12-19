"""Random documents read back as written, to the byte."""

from __future__ import annotations

import json

from hypothesis import given, settings
from hypothesis import strategies as st

import pfig

text = st.text(st.characters(exclude_categories=("Cs",)), max_size=20)
ids = st.from_regex(r"[A-Za-z0-9][A-Za-z0-9._-]{0,8}", fullmatch=True)
numbers = st.one_of(st.integers(-(2**53 - 1), 2**53 - 1), st.floats(allow_nan=False, allow_infinity=False))
colours = st.sampled_from(["red", "DarkOrange", "#1f77b4", "#1F77B4aa"])
maybe = lambda s: st.none() | s  # noqa: E731


@st.composite
def ranges(draw) -> pfig.NumberRange:
    a, b = sorted((draw(numbers), draw(numbers)))
    return pfig.NumberRange(lower=a, upper=b)


@st.composite
def artists(draw, data: str):
    kind = draw(st.sampled_from(["line", "scatter", "stem", "timeSeries", "image"]))
    common = dict(data=data, label=draw(maybe(text)))
    if kind == "line":
        return pfig.Line(y=draw(ids), x=draw(maybe(ids)), color=draw(maybe(colours)), alpha=draw(maybe(st.floats(0, 1))),
                         line_width=draw(maybe(st.floats(0.01, 10))), marker=draw(maybe(st.sampled_from(pfig.MARKERS))),
                         fill=draw(maybe(st.builds(pfig.Fill, color=colours, baseline=maybe(numbers)))), **common)
    if kind == "scatter":
        return pfig.Scatter(y=draw(ids), x=draw(maybe(ids)), size=draw(maybe(st.floats(0.1, 100))),
                            edge_width=draw(maybe(st.floats(0, 3))), **common)
    if kind == "stem":
        return pfig.Stem(y=draw(ids), baseline=draw(maybe(numbers)), **common)
    if kind == "timeSeries":
        return pfig.TimeSeries(y=draw(ids), target_buckets=draw(maybe(st.integers(1, 10**6))), **common)
    return pfig.Image(image=draw(ids), colormap=draw(maybe(st.sampled_from(pfig.COLORMAPS))), **common)


@st.composite
def packages(draw) -> pfig.FigurePackage:
    data = draw(ids)
    panels = []
    for number in range(draw(st.integers(1, 3))):
        panels.append(pfig.Panel(
            id=f"p{number}", title=draw(maybe(text)), legend=draw(maybe(st.booleans())),
            x=pfig.ContinuousAxis(label=draw(maybe(text)), limits=draw(maybe(ranges())), share_group=f"x{number}"),
            y=pfig.ContinuousAxis(unit=draw(maybe(text)), inverted=draw(maybe(st.booleans()))),
            artists=draw(st.lists(artists(data), max_size=3)),
            decorations=draw(st.lists(st.builds(pfig.XSpan, range=ranges(), label=maybe(text)), max_size=2))))
    return pfig.FigurePackage(
        datasets=[pfig.HeldDataset(id=data, data_sha256=draw(st.from_regex(r"[0-9a-f]{64}", fullmatch=True)))],
        figure=pfig.Figure(id=draw(ids), title=draw(text.filter(bool)), caption=draw(maybe(text)), panels=panels),
        views=[pfig.View(id="v", actions=[pfig.SetLimits(panel="p0", axis="x", range=draw(ranges()))])])


@settings(max_examples=200, deadline=None)
@given(packages())
def test_a_document_reads_back_as_written(package):
    data = pfig.dumps(package)
    assert pfig.loads(data) == package
    assert pfig.dumps(pfig.loads(data)) == data
    assert data.decode("utf-8") == json.dumps(json.loads(data), sort_keys=True, indent=2, ensure_ascii=False) + "\n"
