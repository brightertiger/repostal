"""Run C libpostal (through the `postal` binding of whichever venv runs this) on the
evaluation sets and map its output onto repostal's word tokens.

python -m repostal_training.eval.libpostal_preds data/sets OUT_DIR [--sets clean ... real] [--bench N]
Stdlib + postal only, so it runs in any venv with the `postal` binding: one built on
libpostal's default model and one on its Senzing model give the two baselines. No
language or country hints are passed (our models get none either).

Mapping: libpostal returns normalised component strings, composed (NFC) even when the
input is not. We compose and casefold the letters, digits and marks of each input word and
of the components, align the two character sequences
(identical in the common case, difflib otherwise) and give each of our words the
majority label of its characters. A word with no aligned character gets no label.
Writes OUT_DIR/{set}.jsonl (one list of label names or null per row; real.jsonl: the
parsed parts per query), each with its {set}.meta.json (repostal_training.eval.sidecar), and
OUT_DIR/bench.json (single-thread microseconds per parse_address call, over the first N clean rows; written when clean is run). Score them with
python -m repostal_training.eval.score OUT_DIR.
"""
import argparse
import collections
import difflib
import json
import os
import time
import unicodedata

from postal.parser import parse_address

from .sidecar import describe, start


def keep(c):
    return c.isalnum() or unicodedata.category(c).startswith("M")


def align(text, words, comps):
    tb = text.encode()
    owner = []  # word index per character of T
    tchars = []
    for wi, (s, e) in enumerate(words):
        for c in unicodedata.normalize("NFC", tb[s:e].decode("utf-8", "replace")):
            if keep(c):
                for k in c.casefold():
                    tchars.append(k); owner.append(wi)
    lchars, llab = [], []
    for v, lab in comps:
        for c in unicodedata.normalize("NFC", v):
            if keep(c):
                for k in c.casefold():
                    lchars.append(k); llab.append(lab)
    votes = [collections.Counter() for _ in words]
    if tchars == lchars:
        for o, l in zip(owner, llab):
            votes[o][l] += 1
    else:
        sm = difflib.SequenceMatcher(None, tchars, lchars, autojunk=False)
        for a, b, n in sm.get_matching_blocks():
            for k in range(n):
                votes[owner[a + k]][llab[b + k]] += 1
    return [v.most_common(1)[0][0] if v else None for v in votes], tchars == lchars


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--sets", nargs="*", default=["clean", "noisy1", "noisy2", "noisy3", "fresh", "real"])
    ap.add_argument("--bench", type=int, default=50000)
    a = ap.parse_args()
    sets, nbench = a.sets_dir, a.bench
    os.makedirs(a.out_dir, exist_ok=True)
    t = time.perf_counter()
    parse_address("warm up")
    info = {"load_s": time.perf_counter() - t}
    for name in a.sets:
        rows = [json.loads(l) for l in open(f"{sets}/{name}.jsonl", encoding="utf-8")]
        start(f"{a.out_dir}/{name}.jsonl", describe(name, f"{sets}/{name}.jsonl", len(rows)))
        if name == "real":  # the parsed parts per query, as repostal_training.eval.real reads them
            with open(f"{a.out_dir}/real.jsonl", "w", encoding="utf-8") as out:
                for r in rows:
                    out.write(json.dumps({"id": r["id"], "raw": parse_address(r["text"])}, ensure_ascii=False) + "\n")
            continue
        exact = 0
        times = []
        with open(f"{a.out_dir}/{name}.jsonl", "w", encoding="utf-8") as out:
            for i, r in enumerate(rows):
                s = time.perf_counter()
                comps = parse_address(r["text"])
                dt = time.perf_counter() - s
                if name == "clean" and i < nbench:
                    times.append(dt)
                labs, ex = align(r["text"], r["words"], comps)
                exact += ex
                out.write(json.dumps(labs) + "\n")
        info[f"{name}_char_exact_share"] = exact / len(rows)
        if times:
            times.sort()
            info["us_median"] = times[len(times) // 2] * 1e6
            info["us_p99"] = times[int(len(times) * 0.99)] * 1e6
            info["bench_n"] = len(times)
        print(name, info, flush=True)
    if "clean" in a.sets:  # the timings come from clean
        json.dump(info, open(f"{a.out_dir}/bench.json", "w"), indent=1)


if __name__ == "__main__":
    main()
