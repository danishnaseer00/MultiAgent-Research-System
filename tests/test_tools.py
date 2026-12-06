from app.tools.exa_tool import _stable_key
from app.tools.openalex_tool import _abstract_from_inverted_index


def test_openalex_abstract_reconstruction():
    index = {"world": [1], "hello": [0], "again": [2]}
    assert _abstract_from_inverted_index(index) == "hello world again"


def test_openalex_abstract_handles_missing_or_bad_data():
    assert _abstract_from_inverted_index(None) == ""
    assert _abstract_from_inverted_index({}) == ""
    assert _abstract_from_inverted_index({"hello": "not-a-list"}) == ""


def test_exa_citation_keys_are_stable():
    url = "https://example.com/paper"
    key = _stable_key(url)

    assert key == _stable_key(url)
    assert key.startswith("exa_")
    assert len(key) == 12
