"""Saved predictions are scored only against the set file they were made on, and only when they
are all there; a file without a sidecar is scored with a warning. No torch needed."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from repostal_training import eval as E  # noqa: E402
from repostal_training.eval.score import score_dir, write_preds  # noqa: E402
from repostal_training.eval.sidecar import describe, meta_path  # noqa: E402


def test_predictions_are_checked_against_their_set(tmp_path, monkeypatch, capsys):
    sets, preds = tmp_path / "clean.jsonl", str(tmp_path / "preds" / "clean.jsonl")
    monkeypatch.setitem(E.SETS, "clean", str(sets))
    row = {"text": "Bern", "labels": [E.LABEL_ID["city"]], "words": [[0, 4]], "cc": "ch", "lang": "de"}
    sets.write_text((json.dumps(row) + "\n") * 4)
    (tmp_path / "build.json").write_text(json.dumps({"clean": {"kept": 4, "sets_version": 2}}))

    def predict(n, limit=None):
        write_preds(preds, [["city"]] * n, describe("clean", str(sets), n, limit))

    def scored():
        return score_dir(os.path.dirname(preds))["clean"]["n"]

    predict(4)
    assert json.load(open(meta_path(preds)))["set_version"] == {"sets_version": 2}
    assert scored() == 4 and capsys.readouterr().err == ""
    predict(2, limit=2)
    assert scored() == 2

    predict(4)
    with open(preds, "w") as f:  # a run that died after 3 rows
        f.write('["city"]\n' * 3)
    with pytest.raises(SystemExit) as e:
        scored()
    assert preds in str(e.value) and str(sets) in str(e.value)

    predict(4)
    sets.write_text((json.dumps({**row, "cc": "de"}) + "\n") * 4)  # same length, other rows
    with pytest.raises(SystemExit) as e:
        scored()
    assert preds in str(e.value) and str(sets) in str(e.value)

    os.remove(meta_path(preds))
    assert scored() == 4
    assert capsys.readouterr().err.count("warning") == 1
