import pytest

from seriessource import canonical, digest


def test_keys_sorted_and_no_whitespace():
    assert canonical({"b": 1, "a": [True, None, "x"]}) == b'{"a":[true,null,"x"],"b":1}'


def test_keys_sorted_by_utf16_code_units():
    # U+10000 is a surrogate pair (D800 DC00), sorting before U+E000 in UTF-16.
    assert canonical({"\ue000": 1, "\U00010000": 2}) == '{"\U00010000":2,"\ue000":1}'.encode()


def test_string_escaping():
    assert canonical('a"b\\c\n\x01é') == b'"a\\"b\\\\c\\n\\u0001\xc3\xa9"'


def test_floats_are_refused():
    with pytest.raises(TypeError):
        canonical({"x": 1.5})


def test_digest_is_sha256_hex():
    assert len(digest({"a": 1})) == 64
