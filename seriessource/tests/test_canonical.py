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


# RFC 8785's own examples.


def test_rfc8785_sorting_example():
    """Section 3.2.3: properties sorted by UTF-16 code units."""
    value = {
        "\u20ac": "Euro Sign",
        "\r": "Carriage Return",
        "\ufb33": "Hebrew Letter Dalet With Dagesh",
        "1": "One",
        "\U0001f600": "Emoji: Grinning Face",
        "\u0080": "Control",
        "\u00f6": "Latin Small Letter O With Diaeresis",
    }
    expected = ('{"\\r":"Carriage Return","1":"One","\u0080":"Control",'
                '"\u00f6":"Latin Small Letter O With Diaeresis","\u20ac":"Euro Sign",'
                '"\U0001f600":"Emoji: Grinning Face","\ufb33":"Hebrew Letter Dalet With Dagesh"}')
    assert canonical(value) == expected.encode("utf-8")


def test_rfc8785_string_example():
    """Section 3.2.2.2: "\\u20ac$\\u000F\\u000aA'\\u0042\\u0022\\u005c\\\\\\"\\/"."""
    text = "\u20ac$\u000f\nA'B\"\\\\\"/"
    assert canonical(text) == '"\u20ac$\\u000f\\nA\'B\\"\\\\\\\\\\"/"'.encode("utf-8")


def test_rfc8785_literals_and_whitespace():
    """Section 3.2.4's literals, with its whitespace removed."""
    assert canonical({"literals": [None, True, False]}) == b'{"literals":[null,true,false]}'


def test_control_characters_and_del():
    assert canonical("\x7f\x1f") == b'"\x7f\\u001f"'  # DEL is not escaped


def test_lone_surrogate_and_big_integers_are_refused():
    with pytest.raises(TypeError):
        canonical("\ud800")
    with pytest.raises(TypeError):
        canonical(2**53 + 1)
    assert canonical(2**53) == b"9007199254740992"
