"""Score a bundle through the package, as a user runs it: repostal.Parser(BUNDLE).parse(text)
on each row, one row per run and one thread (int8 results depend on the batch, so this is the
only honest way to score an int8 bundle).

  python -m repostal_training.score_bundle BUNDLE OUT_DIR [--sets clean noisy3 real] [--limit N]

The components' character spans are mapped back to the rows' words (byte spans): a word
takes the label of the component that contains it (None when none does). Writes
OUT_DIR/preds/<set>.jsonl (and its .meta.json), OUT_DIR/scores.json (the shared scorer) and
OUT_DIR/speed.json (median and p99 ms per address over every row parsed, and the bundle's size in MB).
"""
import argparse
import json
import os
import time

import numpy as np

from . import runtime
from .eval import load_set, set_path
from .eval.score import headline, score_dir, write_preds, write_real_preds
from .eval.sidecar import describe

repostal = runtime()  # the package as shipped


def word_labels(text, words, comps):
    """Label of each word (byte span) from components (character spans)."""
    cb = np.cumsum([0] + [len(c.encode()) for c in text])
    spans = [(cb[c.start], cb[c.end], c.label) for c in comps]
    out, j = [], 0
    for s, e in words:
        while j < len(spans) and spans[j][1] <= s:
            j += 1
        out.append(spans[j][2] if j < len(spans) and spans[j][0] <= s and e <= spans[j][1] else None)
    return out


def main():
    ap = argparse.ArgumentParser(prog="python -m repostal_training.score_bundle")
    ap.add_argument("bundle")
    ap.add_argument("out")
    ap.add_argument("--sets", nargs="*", default=["clean", "noisy3", "real"])
    ap.add_argument("--limit", type=int, help="the first N rows of each held-out set (real: all)")
    a = ap.parse_args()
    parser = repostal.Parser(a.bundle, threads=1)
    parser.parse("warm up")
    ms, pred_dir = [], os.path.join(a.out, "preds")
    for s in a.sets:
        limit = None if s == "real" else a.limit
        rows = load_set(s, limit)
        meta = describe(s, set_path(s), len(rows), limit)
        preds = []
        for r in rows:
            t0 = time.perf_counter()
            p = parser.parse(r["text"])
            ms.append((time.perf_counter() - t0) * 1000)
            preds.append(p)
        if s == "real":
            write_real_preds(os.path.join(pred_dir, "real.jsonl"),
                             {r["id"]: [(c.value, c.label) for c in p.components] for r, p in zip(rows, preds)},
                             meta)
        else:
            write_preds(os.path.join(pred_dir, f"{s}.jsonl"),
                        [word_labels(r["text"], r["words"], p.components) for r, p in zip(rows, preds)], meta)
        print(s, len(rows), "rows", flush=True)
    scores = score_dir(pred_dir, a.sets)
    json.dump(scores, open(os.path.join(a.out, "scores.json"), "w"), indent=1, ensure_ascii=False)
    mb = sum(os.path.getsize(os.path.join(a.bundle, f)) for f in os.listdir(a.bundle)) / 1e6
    speed = {"rows": len(ms), "ms_median": float(np.median(ms)), "ms_p99": float(np.percentile(ms, 99)),
             "mb": mb}
    json.dump(speed, open(os.path.join(a.out, "speed.json"), "w"), indent=1)
    print(headline(scores))
    print(speed)


if __name__ == "__main__":
    main()
