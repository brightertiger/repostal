"""Behaviour test against a real model: the default model (downloaded on first use), or a
local bundle given as  REPOSTAL_TEST_BUNDLE=/path/to/bundle pytest"""
import os
from concurrent.futures import ThreadPoolExecutor

import pytest
from huggingface_hub.utils import LocalEntryNotFoundError

import repostal

BUNDLE = os.environ.get("REPOSTAL_TEST_BUNDLE")  # None: the default model

TEXTS = [
    "221B Baker Street, London NW1 6XE, UK",
    "Lerchenrain 20, 8046 Zürich, ZH",
    "ул.Ленина 12, кв. 5, Москва, 101000",
    "東京都新宿区西新宿2-8-1",
    "100 Main St.,Suite #4B , Springfield IL 62701 , USA",
    "วัดช่องเขาเทพประสิทธิ์, ระนอง, Thailand",
    "شارع الملك فهد، الرياض 12271",
    "",
    "   ",
    "Hauptstraße 5 " * 300,  # longer than the model reads
]


def test_parse(tmp_path):
    parser = repostal.Parser(BUNDLE)
    single = [parser.parse(t) for t in TEXTS]
    for t, r in zip(TEXTS, single):
        assert r.text == t
        assert [c.start for c in r.components] == sorted(c.start for c in r.components)
        for c in r.components:
            assert c.value == t[c.start:c.end] == c.value.strip()
            assert c.label in parser.labels and 0 < c.score <= 1
    assert single[7].components == single[8].components == ()
    assert single[-1].truncated and not single[0].truncated

    assert parser.parse_batch(TEXTS) == single
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(parser.parse, TEXTS * 4)) == single * 4
    with pytest.raises(TypeError):
        parser.parse(None)
    with pytest.raises(LocalEntryNotFoundError):  # an empty cache, and no download allowed
        repostal.Parser("small", cache_dir=str(tmp_path), local_files_only=True)
