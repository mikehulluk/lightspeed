"""Every example runs."""

import pathlib
import runpy

import pytest

import seriessource as ss

EXAMPLES = sorted((pathlib.Path(__file__).parent.parent / "examples").glob("*/*.py"))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_example_runs(path, capsys):
    if path.parent.name == "l2" and not hasattr(ss, "RecordingSpec"):
        pytest.skip("level 2 is planned, not built (step 3)")
    runpy.run_path(str(path), run_name="__main__")
    assert capsys.readouterr().out
