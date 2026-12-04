"""Evaluation shared by training, export and the baselines: the label set, the test
sets and the scorer.

- `LABELS`: the label names, in the id order of every model, data file and prediction.
- `SETS`: test-set name -> path under the training directory (built by
  repostal_training.data.build_sets).
  `load_set` reads one.
- `repostal_training.eval.score`: the scorer, and `python -m repostal_training.eval.score`,
  which scores
  saved prediction files.
- `repostal_training.eval.real`: the real-address score, strict and ward-lenient.
- `repostal_training.eval.libpostal_preds`: libpostal's predictions on the test sets.
- `repostal_training.eval.predict`: a trained model's predictions and scores.
"""
import json
import os

from .. import REPO

LABELS = [
    "house", "category", "near", "house_number", "road", "unit", "level", "staircase",
    "entrance", "po_box", "postcode", "suburb", "city_district", "city", "island",
    "state_district", "state", "country_region", "country", "world_region",
]
LABEL_ID = {l: i for i, l in enumerate(LABELS)}

# held-out sets: rows {text, labels, words, cc, lang[, source][, ops]}
HELDOUT = ("clean", "noisy1", "noisy2", "noisy3", "fresh")
# real: the real-address set, rows {id, text, fields, cc_box, truth, ...}
SETS = {name: f"data/sets/{name}.jsonl" for name in HELDOUT + ("real",)}


def set_path(name):
    """Absolute path of a named test set (a path that is not a set name is returned as is)."""
    return os.path.join(REPO, SETS[name]) if name in SETS else name


def load_set(name, limit=None):
    """Rows of a test set (name or path); the first `limit` rows when limit is set (not 0)."""
    rows = []
    with open(set_path(name), encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            rows.append(json.loads(line))
    return rows
