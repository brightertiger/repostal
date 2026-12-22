"""The scorer, for every model and for the libpostal baselines.

Held-out rows are {text, labels, words, cc, lang[, source][, ops]}; a prediction is, per
row, the label (id or name) of each word, or None when the system's output could not be
put on the row's words.

- full_parse: every word label right (a None or wrong-length prediction is wrong);
- token_acc, per-label F1, macro_f1;
- four_field: every one of city, state, country and postcode is right, each either
  exactly the gold span or correctly absent (a field's span is the positions of the words
  with that label, so the right text at another place in the line is wrong); every other
  label is ignored. The real-address score (repostal_training.eval.real) compares the
  fields' text instead: its truth has no word positions;
- four_field_lenient: as four_field, but a gold city that is a ward (it ends in 区, 區,
  구, -ku or ward; the ward rule of repostal_training.eval.real) also counts when its words were
  predicted as city_district, alone or after the predicted city;
- breakdowns (n, full_parse, four_field, four_field_lenient) by country, script, source
  (rows that carry one) and noise operation (noisy3 rows; a row counts under each op).

    python -m repostal_training.eval.score PRED_DIR [--sets clean noisy3 ...] [--out FILE]

scores saved predictions: PRED_DIR/<set>.jsonl has one line per row of the set (a list
of label ids or names, or null; {"pred": [...]} is read too), PRED_DIR/real.jsonl one
{"id", "raw": [[text, label], ...]} per real-address query. The sidecar the writers put beside
each file (repostal_training.eval.sidecar) is checked against the set; a file without one is
scored with a warning. Writes FILE (default PRED_DIR/../scores.json).
"""
import argparse
import collections
import json
import os
import unicodedata

from . import HELDOUT, LABELS, load_set, set_path
from .real import ends_in_ward, load_queries, score_real, ward_as_district
from .sidecar import start, verify, warn_unverified

FOUR = ("city", "state", "country", "postcode")
INDIC = {"BENGALI", "GURMUKHI", "GUJARATI", "ORIYA", "TAMIL", "TELUGU", "KANNADA", "MALAYALAM", "SINHALA"}
SCRIPT = {"LATIN": "Latin", "CYRILLIC": "Cyrillic", "ARABIC": "Arabic", "CJK": "Han", "HANGUL": "Hangul",
          "DEVANAGARI": "Devanagari", "THAI": "Thai", "GREEK": "Greek", "HEBREW": "Hebrew"}


def script_of(text):
    """The main script of a text (Kana wins when present)."""
    c = collections.Counter()
    for ch in text:
        if unicodedata.category(ch).startswith("L"):
            try:
                w = unicodedata.name(ch).split()[0]
            except ValueError:
                w = "?"
            c["KANA" if w in ("HIRAGANA", "KATAKANA") else w] += 1
    if not c:
        return "other"
    if c["KANA"]:
        return "Kana"
    w = c.most_common(1)[0][0]
    return "other Indic" if w in INDIC else SCRIPT.get(w, "other")


def spans(labels):
    """{label: indices of its words} for word labels (names)."""
    out = {}
    for i, l in enumerate(labels):
        if l is not None:
            out.setdefault(l, []).append(i)
    return out


def is_ward(row, words):
    """Whether the text of these words (joined by a space) ends in a ward marker."""
    b = row["text"].encode()
    city = " ".join(b[s:e].decode("utf-8", "replace") for s, e in (row["words"][i] for i in words))
    return ends_in_ward(city)


def four_field(row, gold, pred):
    """(strict, ward-lenient) for one row; gold and pred are label-name lists."""
    if pred is None:
        return False, False
    g, p = spans(gold), spans(pred)
    if any(g.get(f) != p.get(f) for f in ("state", "country", "postcode")):
        return False, False
    if g.get("city") == p.get("city"):
        return True, True
    gc = g.get("city")
    same = ward_as_district(gc, p.get("city", []), p.get("city_district"), norm=list, seps=([],))
    return False, same and is_ward(row, gc)


def _names(p):
    if isinstance(p, dict):
        p = p.get("pred")
    if p is None:
        return None
    return [LABELS[x] if isinstance(x, int) else x for x in p]


def score(rows, preds):
    """Scores of predictions on held-out rows (see the module text)."""
    tp, fp, fn = collections.Counter(), collections.Counter(), collections.Counter()
    tot = collections.Counter()
    groups = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for r, p in zip(rows, preds):
        gold = [LABELS[i] for i in r["labels"]]
        p = _names(p)
        if p is not None and len(p) != len(gold):
            p = None
        q = p if p is not None else [None] * len(gold)
        right = p is not None and q == gold
        ff, ffl = four_field(r, gold, p)
        for g, x in zip(gold, q):
            tot["tok_n"] += 1
            if g == x:
                tot["tok"] += 1; tp[g] += 1
            else:
                fn[g] += 1
                if x is not None:
                    fp[x] += 1
        keys = [("cc", r["cc"]), ("script", script_of(r["text"]))]
        if "source" in r:
            keys.append(("source", r["source"]))
        keys += [("op", o) for o in r.get("ops", ())]
        for k in [("all", "all")] + keys:
            c = groups[k[0]][k[1]]
            c["n"] += 1; c["full_parse"] += right; c["four_field"] += ff; c["four_field_lenient"] += ffl
    f1 = {}
    for l in LABELS:
        if tp[l] + fn[l] > 0:
            f1[l] = 2 * tp[l] / (2 * tp[l] + fp[l] + fn[l])
    rate = lambda c: {"n": c["n"], **{k: c[k] / max(c["n"], 1)  # noqa: E731
                                      for k in ("full_parse", "four_field", "four_field_lenient")}}
    out = {**rate(groups["all"]["all"]), "token_acc": tot["tok"] / max(tot["tok_n"], 1),
           "macro_f1": sum(f1.values()) / max(len(f1), 1), "f1": f1, "support": {l: tp[l] + fn[l] for l in f1}}
    for g in ("cc", "script", "source", "op"):
        if g in groups:
            out[f"per_{g}"] = {k: rate(v) for k, v in sorted(groups[g].items(), key=lambda kv: -kv[1]["n"])}
    return out


def read_preds(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def write_preds(path, preds, meta):
    """Predictions and their sidecar (`meta`: repostal_training.eval.sidecar.describe)."""
    start(path, meta)
    with open(path, "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")


def write_real_preds(path, raws, meta):
    write_preds(path, [{"id": i, "raw": raw} for i, raw in raws.items()], meta)


def score_dir(pred_dir, sets=None):
    """Scores of every prediction file in PRED_DIR (or of `sets`): {set: scores}. A
    prediction file shorter than its set scores the set's first rows: a --limit run, or an
    unexplained one when the file has no sidecar (see repostal_training.eval.sidecar)."""
    out, unverified = {}, []
    for name in sets or [s for s in HELDOUT + ("real",) if os.path.exists(f"{pred_dir}/{s}.jsonl")]:
        path = f"{pred_dir}/{name}.jsonl"
        preds = read_preds(path)
        if not verify(path, name, set_path(name), len(preds)):
            unverified.append(path)
        if name == "real":
            out[name] = score_real(load_queries(), {p["id"]: p["raw"] for p in preds})
        else:
            out[name] = score(load_set(name, len(preds)), preds)
    warn_unverified(unverified)
    return out


def headline(scores):
    """One line per set: the numbers that choose a model."""
    lines = []
    for name, s in scores.items():
        if name == "real":
            lines.append(f"{name:7s} n={s['n']:7d} strict {100 * s['strict']:.2f} lenient {100 * s['lenient']:.2f}")
        else:
            lines.append(f"{name:7s} n={s['n']:7d} four-field {100 * s['four_field']:.2f} / lenient "
                         f"{100 * s['four_field_lenient']:.2f}  full parse {100 * s['full_parse']:.2f}  "
                         f"token {100 * s['token_acc']:.2f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(prog="python -m repostal_training.eval.score")
    ap.add_argument("pred_dir")
    ap.add_argument("--sets", nargs="*")
    ap.add_argument("--out")
    a = ap.parse_args()
    scores = score_dir(a.pred_dir, a.sets)
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.pred_dir)), "scores.json")
    json.dump(scores, open(out, "w"), indent=1, ensure_ascii=False)
    print(headline(scores))
    print("wrote", out)


if __name__ == "__main__":
    main()
