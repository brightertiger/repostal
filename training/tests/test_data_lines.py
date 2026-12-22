"""The shared line parser, and the held-out split on pinned lines (the published evaluation
sets depend on it: if this fails, fix the code, not the values)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from repostal_training.data.lines import HELD_PCT, parse_tokens, split_line  # noqa: E402


def test_parser():
    lang, cc, tagged = split_line("en\tus\t12/house_number a/b/road |/FSEP York/city\n")
    assert (lang, cc) == ("en", "us")
    assert parse_tokens(tagged.rstrip("\n"), split="space", bare="drop") == [
        ("12", "house_number"), ("a/b", "road"), ("|", "FSEP"), ("York", "city")]
    assert split_line(b"en\tus\n") is None
    bad = b"x/road  bare\n"  # an empty token and one without "/"
    assert parse_tokens(bad, split="space", bare="drop") == [(b"x", b"road")]
    assert parse_tokens(bad, split="whitespace", bare="cut") == [(b"x", b"road"), (b"bar", b"bare")]
    assert parse_tokens(bad.rstrip(), split="space", bare="cut") == [(b"x", b"road"), (b"", b""), (b"bar", b"bare")]


def test_lone_cr_stays_in_its_line(tmp_path):
    from repostal_training.data.shuffle_shards import LineReader
    path = tmp_path / "x.tsv"
    path.write_bytes(b"a\rb\n\r\nc\r\r\nd\r\ne")
    want = ["a\rb\n", "\n", "c\r\n", "d\n", "e"]
    for read in (list, LineReader.readlines, lambda f: list(iter(f.readline, ""))):
        with LineReader(open(path, "rb")) as f:
            assert read(f) == want


def test_split_is_pinned():
    pytest.importorskip("xxhash")
    from repostal_training.data.build_splits import bucket, split_key
    pinned = {
        '0/house_number |/FSEP Hauptstraße/road\n': ('0 hauptstrasse', 3),
        '12/house_number |/FSEP Main/road  St/road -/SEP\n': ('12 main st', 32),
        'İzmir/city bare SEP x/road\textra/city\r\n': ('i̇zmir bar x extra', 73),
    }  # computed with the code that made the split
    for tagged, (key, b) in pinned.items():
        assert split_key(tagged.encode()) == key
        assert bucket(key) == b
    assert {b < HELD_PCT for _, b in pinned.values()} == {True, False}
