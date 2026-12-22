"""Behaviour test of the shared scorer (python tests/test_scorer.py, or pytest)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from repostal_training.eval import LABEL_ID as L  # noqa: E402
from repostal_training.eval.real import lenient_ok, parse_ok  # noqa: E402
from repostal_training.eval.score import score  # noqa: E402


def row(words, labels, cc, source):
    text = " ".join(words)
    spans, pos = [], 0
    for w in words:
        spans.append([pos, pos + len(w.encode())])
        pos += len(w.encode()) + 1
    return {"text": text, "labels": [L[l] for l in labels], "words": spans, "cc": cc, "lang": "", "source": source}


def test_scorer():
    zurich = row(["Lerchenrain", "20", "8046", "Zürich"], ["road", "house_number", "postcode", "city"], "ch", "senzing")
    osaka = row(["大阪市都島区", "1"], ["city", "house_number"], "jp", "gen-places")
    rows = [zurich, zurich, osaka, osaka]
    preds = [
        [L["road"], L["house_number"], L["postcode"], L["city"]],  # all right
        ["house", "house_number", "postcode", "city"],              # four fields right, road wrong
        ["city_district", "house_number"],                         # ward as city_district: lenient only
        None,                                                      # no usable output
    ]
    s = score(rows, preds)
    assert s["n"] == 4 and s["full_parse"] == 0.25
    assert s["four_field"] == 0.5 and s["four_field_lenient"] == 0.75
    assert s["per_source"]["senzing"]["four_field"] == 1.0 and s["per_source"]["gen-places"]["four_field_lenient"] == 0.5
    assert s["per_cc"]["jp"]["n"] == 2 and s["per_script"]["Han"]["n"] == 2
    assert abs(s["token_acc"] - 8 / 12) < 1e-9
    # the right text at the wrong words: city and state swapped
    ny = row(["New", "York", "New", "York"], ["city", "city", "state", "state"], "us", "senzing")
    swapped = score([ny, ny], [["state", "state", "city", "city"], ["city", "city", "state", "state"]])
    assert swapped["four_field"] == swapped["four_field_lenient"] == 0.5
    # real-address set: the ward rule (中央区 under Tokyo) and postcode normalisation
    q = {"fields": {"city": "中央区", "postcode": "104-0061"}, "truth": {}}
    raw = [("東京都", "state"), ("中央区", "city_district"), ("1040061", "postcode")]
    assert parse_ok(q, raw)["all"] is False and lenient_ok(q, raw)["all"] is True


if __name__ == "__main__":
    test_scorer()
    print("ok")
