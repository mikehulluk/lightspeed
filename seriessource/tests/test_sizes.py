"""Sizes as people write them: `format_size` and `parse_size`."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

import seriessource as ss


@pytest.mark.parametrize("text, size", [
    ("4 GB", 4_000_000_000), ("100GB", 100_000_000_000), ("1.5 MB", 1_500_000), ("512 KiB", 524_288),
    ("2 gib", 2 * 2**30), ("999 bytes", 999), ("1 byte", 1), ("1000", 1000), (" 3 TB ", 3 * 10**12),
    ("0", 0), (".5 KB", 500), ("10 B", 10),
])
def test_parse_size(text, size):
    assert ss.parse_size(text) == size


@pytest.mark.parametrize("text", ["", "GB", "4 GBs", "-1 GB", "1e9", "nan", "4 G B", "four GB", "4 PB", "1,000"])
def test_parse_size_refuses_what_is_not_a_size(text):
    with pytest.raises(ValueError, match="is not a size"):
        ss.parse_size(text)


def test_parse_size_takes_text():
    with pytest.raises(TypeError, match="takes text"):
        ss.parse_size(4)


@given(st.integers(min_value=0, max_value=10**15))
def test_format_size_reads_back_within_its_rounding(size):
    read = ss.parse_size(ss.format_size(size))
    # One decimal of its unit: within 5% (exact below 1000 bytes).
    assert abs(read - size) <= 0.05 * size
