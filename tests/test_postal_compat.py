"""pypostal-compatible import: shape, order and labels on a real address (default model)."""
from repostal.postal.parser import parse_address


def test_parse_address():
    text = "221B Baker Street, London NW1 6XE, UK"
    parts = parse_address(text, language="en", country="gb")  # hints are accepted
    assert parts and all(isinstance(p, tuple) and len(p) == 2 for p in parts)
    assert all(isinstance(v, str) and isinstance(label, str) for v, label in parts)
    assert [v for v, _ in parts] == sorted((v for v, _ in parts), key=text.index)  # text order
    d = {label: v for v, label in parts}
    assert d["postcode"] == "NW1 6XE" and d["road"] == "Baker Street"
