import importlib

import numpy as np
import pytest

downloads_module = importlib.import_module("seriessource.downloads")


@pytest.fixture
def ramp(tmp_path):
    """A .npy file of 200,000 float64 values: four blocks, the last short."""
    path = tmp_path / "ramp.npy"
    np.save(path, np.arange(200_000, dtype=np.float64))
    return path


@pytest.fixture(autouse=True)
def isolated_downloads(tmp_path, monkeypatch):
    settings = downloads_module._settings
    monkeypatch.setattr(settings, "folder", tmp_path / "downloads")
    monkeypatch.setattr(settings, "mode", "auto")
    monkeypatch.setattr(settings, "allow", None)
    monkeypatch.setattr(settings, "block", ())
    return settings
